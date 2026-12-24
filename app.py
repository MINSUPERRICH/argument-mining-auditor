import json
import os
import tempfile
from typing import Any

import networkx as nx
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from google import genai
from google.genai import types
from pinecone import Pinecone
from pyvis.network import Network

st.set_page_config(
    page_title="Argument Mining & Law Auditor",
    page_icon="⚖️",
    layout="wide",
)


# ------------------------------------------------------------------
# 1. Clients (Cached for Streamlit Cloud CPU / Memory Efficiency)
# ------------------------------------------------------------------
@st.cache_resource
def get_gemini_client() -> genai.Client:
    api_key = st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", ""))
    if not api_key:
        raise ValueError("GEMINI_API_KEY가 Streamlit Secrets 또는 환경변수에 설정되지 않았습니다.")
    return genai.Client(api_key=api_key)


@st.cache_resource
def get_pinecone_index():
    api_key = st.secrets.get("PINECONE_API_KEY", os.getenv("PINECONE_API_KEY", ""))
    index_name = st.secrets.get("PINECONE_INDEX_NAME", os.getenv("PINECONE_INDEX_NAME", ""))
    if not api_key or not index_name:
        return None
    pc = Pinecone(api_key=api_key)
    return pc.Index(index_name)


# ------------------------------------------------------------------
# 2. Argument Mining Extraction (Gemini Structured JSON)
# ------------------------------------------------------------------
ARGUMENT_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "nodes": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "id": types.Schema(type=types.Type.STRING),
                    "text": types.Schema(type=types.Type.STRING),
                    "type": types.Schema(type=types.Type.STRING, enum=["Claim", "Premise"]),
                },
                required=["id", "text", "type"],
            ),
        ),
        "edges": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "source": types.Schema(type=types.Type.STRING),
                    "target": types.Schema(type=types.Type.STRING),
                    "relation": types.Schema(type=types.Type.STRING, enum=["Support", "Attack"]),
                },
                required=["source", "target", "relation"],
            ),
        ),
    },
    required=["nodes", "edges"],
)


def run_argument_mining(text: str, model_name: str) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    client = get_gemini_client()
    prompt = f"""
다음 에세이 텍스트를 논증 마이닝(Argument Mining) 관점에서 분석하세요.
1. 각 문장 또는 논증 단위를 Claim(주장) 또는 Premise(전제/근거)로 분류합니다.
2. Premise가 Claim을 지지하면 Support, 반박하면 Attack 엣지로 연결합니다.
   - source: Premise의 id (또는 반박/지지 주체 id)
   - target: Claim의 id
3. 근거가 연결되지 않은 Claim도 빠짐없이 nodes에 포함합니다.
4. id는 C1, C2..., P1, P2... 형식으로 고유하게 부여합니다.

텍스트:
\"\"\"{text}\"\"\"
"""
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ARGUMENT_SCHEMA,
            temperature=0.1,
        ),
    )

    raw_text = (response.text or "").strip()
    if not raw_text:
        return [], []

    data = json.loads(raw_text)
    nodes = data.get("nodes", [])
    edges = data.get("edges", [])

    valid_ids = {n["id"] for n in nodes if "id" in n}
    clean_edges = [
        e for e in edges
        if e.get("source") in valid_ids
        and e.get("target") in valid_ids
        and e.get("source") != e.get("target")
    ]
    return nodes, clean_edges


# ------------------------------------------------------------------
# 3. Graph Analysis & Isolated Claim Detection
# ------------------------------------------------------------------
def analyze_argument_graph(
    nodes: list[dict[str, str]],
    edges: list[dict[str, str]],
) -> dict[str, Any]:
    graph = nx.DiGraph()
    node_map: dict[str, dict[str, str]] = {}

    for node in nodes:
        nid = node["id"]
        node_map[nid] = node
        graph.add_node(nid, text=node["text"], node_type=node["type"])

    for edge in edges:
        graph.add_edge(
            edge["source"],
            edge["target"],
            relation=edge.get("relation", "Support"),
        )

    isolated_claims: list[dict[str, str]] = []
    attacked_only_claims: list[dict[str, str]] = []
    supported_claims: list[dict[str, str]] = []

    for node in nodes:
        if node.get("type") != "Claim":
            continue
        nid = node["id"]
        in_edges = list(graph.in_edges(nid, data=True))
        supports = [e for e in in_edges if e[2].get("relation") == "Support"]
        attacks = [e for e in in_edges if e[2].get("relation") == "Attack"]

        if len(in_edges) == 0:
            isolated_claims.append(node)
        elif len(supports) == 0 and len(attacks) > 0:
            attacked_only_claims.append(node)
        else:
            supported_claims.append(node)

    return {
        "graph": graph,
        "node_map": node_map,
        "isolated": isolated_claims,
        "attacked_only": attacked_only_claims,
        "supported": supported_claims,
        "isolated_ids": {n["id"] for n in isolated_claims},
        "attacked_only_ids": {n["id"] for n in attacked_only_claims},
    }


# ------------------------------------------------------------------
# 4. Pinecone Legal Evidence Retrieval (Gemini Embeddings)
# ------------------------------------------------------------------
def embed_query_gemini(text: str, embed_model: str) -> list[float]:
    client = get_gemini_client()
    result = client.models.embed_content(
        model=embed_model,
        contents=text,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    if not result.embeddings or not result.embeddings[0].values:
        raise RuntimeError("Gemini 임베딩 벡터를 받지 못했습니다.")
    return list(result.embeddings[0].values)


def search_pinecone_evidence(
    query_text: str,
    embed_model: str,
    top_k: int = 3,
    namespace: str = "",
) -> list[dict[str, Any]]:
    index = get_pinecone_index()
    if index is None:
        raise ValueError("PINECONE_API_KEY 또는 PINECONE_INDEX_NAME이 설정되지 않았습니다.")

    vector = embed_query_gemini(query_text, embed_model)
    query_kwargs: dict[str, Any] = {
        "vector": vector,
        "top_k": top_k,
        "include_metadata": True,
    }
    if namespace.strip():
        query_kwargs["namespace"] = namespace.strip()

    res = index.query(**query_kwargs)
    if isinstance(res, dict):
        return res.get("matches", [])
    return getattr(res, "matches", []) or []


# ------------------------------------------------------------------
# 5. Interactive PyVis Network Renderer
# ------------------------------------------------------------------
def render_pyvis_graph(
    nodes: list[dict[str, str]],
    edges: list[dict[str, str]],
    isolated_ids: set[str],
    attacked_only_ids: set[str],
) -> str:
    net = Network(
        height="520px",
        width="100%",
        directed=True,
        bgcolor="#ffffff",
        font_color="#1f2937",
    )

    for node in nodes:
        nid = node["id"]
        text = node.get("text", "")
        ntype = node.get("type", "Claim")

        if nid in isolated_ids:
            color, shape, label = "#ef4444", "diamond", f"{nid} (고립)"
        elif nid in attacked_only_ids:
            color, shape, label = "#f59e0b", "triangle", f"{nid} (반박만)"
        elif ntype == "Claim":
            color, shape, label = "#3b82f6", "box", f"{nid} (Claim)"
        else:
            color, shape, label = "#10b981", "ellipse", f"{nid} (Premise)"

        net.add_node(
            nid,
            label=label,
            title=text,
            color=color,
            shape=shape,
        )

    for edge in edges:
        rel = edge.get("relation", "Support")
        edge_color = "#059669" if rel == "Support" else "#dc2626"
        net.add_edge(
            edge["source"],
            edge["target"],
            label=rel,
            color=edge_color,
            arrows="to",
        )

    net.repulsion(node_distance=170, spring_length=190)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as tmp:
        net.save_graph(tmp.name)
        tmp_path = tmp.name

    try:
        with open(tmp_path, "r", encoding="utf-8") as f:
            return f.read()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ------------------------------------------------------------------
# 6. Sidebar Configuration
# ------------------------------------------------------------------
with st.sidebar:
    st.header("모델 및 DB 설정")
    llm_model = st.text_input(
        "Gemini 논증 추출 모델",
        value=st.secrets.get("GEMINI_LLM_MODEL", "gemini-2.5-flash"),
    )
    embed_model = st.text_input(
        "Gemini 임베딩 모델",
        value=st.secrets.get("GEMINI_EMBED_MODEL", "text-embedding-004"),
    )
    pinecone_namespace = st.text_input(
        "Pinecone Namespace (선택)",
        value=st.secrets.get("PINECONE_NAMESPACE", ""),
    )
    top_k = st.slider("추천 판례/조문 수 (top_k)", min_value=1, max_value=10, value=3)

    st.divider()
    title_key = st.text_input("메타데이터 제목 키", value="title")
    body_key = st.text_input("메타데이터 본문 키", value="text")

    st.divider()
    st.markdown(
        "**범례**\n"
        "- 🔴 다이아몬드: 고립된 주장 (근거 없음)\n"
        "- 🟠 삼각형: 반박만 연결된 주장\n"
        "- 🔵 사각형: 근거 연결된 주장\n"
        "- 🟢 타원: 전제/근거 (Premise)"
    )


# ------------------------------------------------------------------
# 7. Main UI
# ------------------------------------------------------------------
st.title("논증 구조 진단기 (Argument Mining Auditor)")
st.caption("에세이의 Claim/Premise 구조를 추출해 고립된 주장을 탐지하고, 기존 Pinecone 법률 DB에서 보강 근거를 찾습니다.")

sample_essay = (
    "EU DSM 지침은 텍스트 및 데이터 마이닝(TDM) 예외를 명시하고 있다. "
    "따라서 현행 저작권법의 기술적 보호조치 규정은 AI 학습을 과도하게 제약한다. "
    "반면 권리자 단체는 무단 크롤링으로 인한 창작 생태계 위축을 우려한다. "
    "결론적으로 모든 AI 모델의 학습 데이터셋은 전면 공개되어야 한다."
)

col_btn1, col_btn2 = st.columns([1, 5])
with col_btn1:
    if st.button("샘플 입력"):
        st.session_state["essay_input"] = sample_essay

essay_text = st.text_area(
    "분석할 에세이 텍스트",
    key="essay_input",
    height=180,
    placeholder="여기에 분석할 에세이 또는 초안을 입력하세요...",
)

if st.button("논증 구조 분석 실행", type="primary"):
    if not essay_text or not essay_text.strip():
        st.warning("분석할 텍스트를 먼저 입력하세요.")
    else:
        try:
            with st.spinner("Gemini로 논증 구조를 분석하는 중..."):
                nodes, edges = run_argument_mining(essay_text.strip(), llm_model.strip())
                analysis = analyze_argument_graph(nodes, edges)

            st.session_state["audit_data"] = {
                "essay_text": essay_text.strip(),
                "nodes": nodes,
                "edges": edges,
                "isolated": analysis["isolated"],
                "attacked_only": analysis["attacked_only"],
                "supported": analysis["supported"],
                "isolated_ids": list(analysis["isolated_ids"]),
                "attacked_only_ids": list(analysis["attacked_only_ids"]),
                "evidence_cache": {},
            }
        except Exception as exc:
            st.error(f"분석 중 오류가 발생했습니다: {exc}")

if "audit_data" in st.session_state:
    data = st.session_state["audit_data"]
    nodes = data["nodes"]
    edges = data["edges"]
    isolated = data["isolated"]
    attacked_only = data["attacked_only"]
    isolated_ids = set(data["isolated_ids"])
    attacked_only_ids = set(data["attacked_only_ids"])
    evidence_cache: dict[str, list[dict[str, Any]]] = data.setdefault("evidence_cache", {})

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("전체 Claim", sum(1 for n in nodes if n.get("type") == "Claim"))
    m2.metric("전체 Premise", sum(1 for n in nodes if n.get("type") == "Premise"))
    m3.metric("고립된 주장", len(isolated))
    m4.metric("반박만 있는 주장", len(attacked_only))

    tab1, tab2, tab3, tab4 = st.tabs([
        "🚨 고립된 주장 & 법률 검색",
        "🕸️ 논증 그래프",
        "📋 노드/엣지 표",
        "💾 내보내기",
    ])

    with tab1:
        if not isolated and not attacked_only:
            st.success("모든 주장에 최소 1개 이상의 지지 근거가 연결되어 있습니다.")

        for item in isolated:
            nid = item["id"]
            with st.container(border=True):
                st.error(f"**[{nid}] 고립된 주장:** {item['text']}")
                if st.button(f"🔍 Pinecone에서 보강 근거 검색 ({nid})", key=f"search_{nid}"):
                    try:
                        with st.spinner("Pinecone 법률 DB 조회 중..."):
                            matches = search_pinecone_evidence(
                                query_text=item["text"],
                                embed_model=embed_model.strip(),
                                top_k=top_k,
                                namespace=pinecone_namespace,
                            )
                        evidence_cache[nid] = matches
                    except Exception as exc:
                        st.error(f"Pinecone 검색 실패: {exc}")

                if nid in evidence_cache:
                    matches = evidence_cache[nid]
                    if not matches:
                        st.info("유사한 법률 자료를 찾지 못했습니다.")
                    else:
                        for idx, match in enumerate(matches, start=1):
                            meta = match.get("metadata", {}) if isinstance(match, dict) else (getattr(match, "metadata", {}) or {})
                            score = match.get("score", 0.0) if isinstance(match, dict) else getattr(match, "score", 0.0)
                            mid = match.get("id", f"match_{idx}") if isinstance(match, dict) else getattr(match, "id", f"match_{idx}")
                            doc_title = meta.get(title_key) or meta.get("source") or mid
                            doc_body = meta.get(body_key) or meta.get("chunk") or str(meta)
                            st.markdown(f"**{idx}. {doc_title}** (score: `{float(score):.4f}`)")
                            st.caption(str(doc_body)[:500] + ("..." if len(str(doc_body)) > 500 else ""))

        for item in attacked_only:
            nid = item["id"]
            with st.warning(f"**[{nid}] 반박만 연결된 주장:** {item['text']}"):
                st.write("지지(Support) 전제가 없어 반론에 취약합니다.")

    with tab2:
        if nodes:
            html_graph = render_pyvis_graph(nodes, edges, isolated_ids, attacked_only_ids)
            components.html(html_graph, height=540, scrolling=True)
        else:
            st.info("시각화할 노드가 없습니다.")

    with tab3:
        df_nodes = pd.DataFrame(nodes)
        if not df_nodes.empty:
            def _status(nid: str) -> str:
                if nid in isolated_ids:
                    return "Isolated"
                if nid in attacked_only_ids:
                    return "AttackedOnly"
                return "Connected"
            df_nodes["status"] = df_nodes["id"].apply(_status)
            st.dataframe(df_nodes, use_container_width=True)
        else:
            st.info("추출된 노드가 없습니다.")

        df_edges = pd.DataFrame(edges)
        if not df_edges.empty:
            st.dataframe(df_edges, use_container_width=True)
        else:
            st.info("추출된 엣지가 없습니다.")

    with tab4:
        export_payload = {
            "essay_text": data["essay_text"],
            "nodes": nodes,
            "edges": edges,
            "isolated_claims": isolated,
            "evidence_matches": evidence_cache,
        }
        st.download_button(
            label="JSON 보고서 다운로드",
            data=json.dumps(export_payload, ensure_ascii=False, indent=2),
            file_name="argument_audit_report.json",
            mime="application/json",
        )
        if nodes:
            df_export = pd.DataFrame(nodes)
            st.download_button(
                label="노드 CSV 다운로드",
                data=df_export.to_csv(index=False).encode("utf-8-sig"),
                file_name="argument_nodes.csv",
                mime="text/csv",
            )