import hmac
import json
import os
import re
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

st.markdown(
    """
    <style>
    /* disabled text_area 가독성 복구 (원문 구간 / 수정 제안 박스) */
    div[data-testid="stTextArea"] textarea:disabled {
        color: #111827 !important;
        -webkit-text-fill-color: #111827 !important;
        background-color: #f9fafb !important;
        opacity: 1 !important;
        border: 1px solid #9ca3af !important;
    }

    /* rerun 중 전체 화면이 과도하게 흐려지는 현상 완화 */
    [data-testid="stAppViewContainer"][data-test-script-state="running"] {
        opacity: 0.92 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# 0. Password Gate (Streamlit Secrets / Env)
# ------------------------------------------------------------------
def require_password() -> None:
    expected = str(st.secrets.get("APP_PASSWORD", os.getenv("APP_PASSWORD", ""))).strip()
    if not expected:
        st.error("APP_PASSWORD가 Streamlit Secrets 또는 환경변수에 설정되지 않았습니다.")
        st.stop()

    if st.session_state.get("auth_ok"):
        return

    st.title("접속 인증 (Argument Mining Auditor)")
    st.caption("이 앱을 사용하려면 비밀번호를 입력하세요.")

    with st.form("password_form", clear_on_submit=False):
        entered = st.text_input("비밀번호", type="password")
        submitted = st.form_submit_button("로그인", type="primary")

    if submitted:
        if hmac.compare_digest(entered, expected):
            st.session_state["auth_ok"] = True
            st.rerun()
        else:
            st.error("비밀번호가 올바르지 않습니다.")

    st.stop()


require_password()


# ------------------------------------------------------------------
# 1. Clients (Cached for Streamlit Cloud CPU / Memory Efficiency)
# ------------------------------------------------------------------
@st.cache_resource
def get_gemini_client() -> genai.Client:
    api_key = str(st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", ""))).strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY가 Streamlit Secrets 또는 환경변수에 설정되지 않았습니다.")
    return genai.Client(api_key=api_key)


@st.cache_resource
def get_pinecone_index():
    api_key = str(st.secrets.get("PINECONE_API_KEY", os.getenv("PINECONE_API_KEY", ""))).strip()
    index_name = str(st.secrets.get("PINECONE_INDEX_NAME", os.getenv("PINECONE_INDEX_NAME", ""))).strip()
    if not api_key or not index_name:
        return None
    pc = Pinecone(api_key=api_key)
    return pc.Index(index_name)


# ------------------------------------------------------------------
# 2. Text Preparation (Footnote / Bibliography Separation)
# ------------------------------------------------------------------
FOOTNOTE_LINE_RE = re.compile(r"^\s*(?:\[\^\d+\]|\[\d+\]|References\b|Bibliography\b)", re.IGNORECASE)


def separate_footnotes(text: str) -> tuple[str, str]:
    lines = text.splitlines()
    body_lines: list[str] = []
    footnote_lines: list[str] = []
    in_footnotes = False

    for line in lines:
        if FOOTNOTE_LINE_RE.match(line):
            in_footnotes = True
        if in_footnotes:
            footnote_lines.append(line)
        else:
            body_lines.append(line)

    body = "\n".join(body_lines).strip()
    footnotes = "\n".join(footnote_lines).strip()
    if not body:
        return text.strip(), ""
    return body, footnotes


# ------------------------------------------------------------------
# 3. Argument Mining Extraction (Gemini Structured JSON)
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
# 4. Graph Analysis & Isolated Claim Detection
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
    edge_counts: dict[str, dict[str, int]] = {}

    for node in nodes:
        nid = node["id"]
        in_edges = list(graph.in_edges(nid, data=True))
        out_edges = list(graph.out_edges(nid, data=True))
        supports = [e for e in in_edges if e[2].get("relation") == "Support"]
        attacks = [e for e in in_edges if e[2].get("relation") == "Attack"]

        edge_counts[nid] = {
            "in_support": len(supports),
            "in_attack": len(attacks),
            "out_links": len(out_edges),
        }

        if node.get("type") != "Claim":
            continue

        if len(in_edges) == 0:
            isolated_claims.append(node)
        elif len(supports) == 0 and len(attacks) > 0:
            attacked_only_claims.append(node)
        else:
            supported_claims.append(node)

    return {
        "graph": graph,
        "node_map": node_map,
        "edge_counts": edge_counts,
        "isolated": isolated_claims,
        "attacked_only": attacked_only_claims,
        "supported": supported_claims,
        "isolated_ids": {n["id"] for n in isolated_claims},
        "attacked_only_ids": {n["id"] for n in attacked_only_claims},
    }


# ------------------------------------------------------------------
# 5. Pinecone Legal Evidence Retrieval & Reinforcement Draft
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
    raw_matches = res.get("matches", []) if isinstance(res, dict) else (getattr(res, "matches", []) or [])

    normalized: list[dict[str, Any]] = []
    for idx, match in enumerate(raw_matches, start=1):
        if isinstance(match, dict):
            meta = match.get("metadata", {}) or {}
            score = float(match.get("score", 0.0) or 0.0)
            mid = match.get("id", f"match_{idx}")
        else:
            meta = getattr(match, "metadata", {}) or {}
            score = float(getattr(match, "score", 0.0) or 0.0)
            mid = getattr(match, "id", f"match_{idx}")
        normalized.append({"id": mid, "score": score, "metadata": meta})
    return normalized


def draft_reinforcement_paragraph(
    claim_text: str,
    matches: list[dict[str, Any]],
    title_key: str,
    body_key: str,
    model_name: str,
) -> str:
    client = get_gemini_client()
    snippets = []
    for i, m in enumerate(matches[:3], start=1):
        meta = m.get("metadata", {}) or {}
        title = meta.get(title_key) or meta.get("source") or m.get("id")
        body = str(meta.get(body_key) or meta.get("chunk") or meta)[:600]
        snippets.append(f"[{i}] {title} (score={m.get('score', 0.0):.4f}): {body}")

    prompt = f"""
고립된 주장(Claim)을 보강하기 위해 검색된 법률 자료를 바탕으로 짧은 지지 문단(Premise)과 다듬어진 주장 연결 초안을 작성하세요.
- 검색 자료에 없는 판례명·조문 번호·수치는 지어내지 마세요.
- 과장된 단정은 피하고 조건·예외를 명확히 하세요.

고립된 주장:
{claim_text}

검색된 법률 자료:
{chr(10).join(snippets)}
"""
    res = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2),
    )
    return (res.text or "").strip()


# ------------------------------------------------------------------
# 6. BriefCatch-Style Drafting & Argument Polish (Audit Queue Only)
# ------------------------------------------------------------------
POLISH_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    properties={
        "issues": types.Schema(
            type=types.Type.ARRAY,
            items=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "id": types.Schema(type=types.Type.STRING),
                    "paragraph_index": types.Schema(type=types.Type.INTEGER),
                    "category": types.Schema(
                        type=types.Type.STRING,
                        enum=["Overclaim", "RebuttalGap", "Structure", "Clarity", "CitationCue"],
                    ),
                    "severity": types.Schema(type=types.Type.STRING, enum=["High", "Medium", "Low"]),
                    "original_span": types.Schema(type=types.Type.STRING),
                    "suggested_span": types.Schema(type=types.Type.STRING),
                    "rationale": types.Schema(type=types.Type.STRING),
                },
                required=[
                    "id", "paragraph_index", "category", "severity",
                    "original_span", "suggested_span", "rationale",
                ],
            ),
        ),
    },
    required=["issues"],
)


def split_paragraphs(text: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    return parts if parts else ([text.strip()] if text.strip() else [])


def _extract_json_fallback(raw: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    return json.loads(cleaned)


def run_draft_polish(
    text: str,
    model_name: str,
    scope: str = "전체 문서",
    paragraph_idx: int = 0,
    max_chars: int = 9000,
) -> dict[str, Any]:
    client = get_gemini_client()
    paragraphs = split_paragraphs(text)
    truncated = False

    if scope == "특정 문단" and 0 <= paragraph_idx < len(paragraphs):
        target_text = paragraphs[paragraph_idx][:max_chars]
        target_block = f"대상 문단 (index={paragraph_idx}):\n{target_text}"
    else:
        indexed = "\n\n".join(f"[문단 {i}] {p}" for i, p in enumerate(paragraphs))
        if len(indexed) > max_chars:
            indexed = indexed[:max_chars]
            truncated = True
        target_block = f"전체 문서:\n{indexed}"

    prompt = f"""
당신은 법률 에세이 및 반박 서면 검토관입니다(BriefCatch 스타일).
점수를 매기지 말고, 다음 텍스트에서 논증·문체상 점검이 필요한 교정 포인트를 최소 1개 이상 찾아 JSON으로 반환하세요.
- original_span은 원문에 실제로 존재하는 정확한 문자열을 우선으로 지정하세요.
- suggested_span은 과장을 줄이고 논증·재반박 설득력을 높인 대체 문구입니다.

{target_block}
"""
    raw = ""
    parse_error = ""
    try:
        res = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=POLISH_SCHEMA,
                temperature=0.2,
            ),
        )
        raw = (res.text or "").strip()
        parsed = json.loads(raw) if raw else {"issues": []}
    except Exception as exc:
        parse_error = str(exc)
        try:
            parsed = _extract_json_fallback(raw) if raw else {"issues": []}
            parse_error = ""
        except Exception as fallback_exc:
            parsed = {"issues": []}
            parse_error = f"{parse_error} / {fallback_exc}"

    issues = parsed.get("issues") if isinstance(parsed, dict) else []
    if not isinstance(issues, list):
        issues = []

    return {
        "issues": issues,
        "truncated": truncated,
        "raw_preview": raw[:400],
        "error": parse_error,
    }


def apply_issue_to_text(text: str, original_span: str, suggested_span: str) -> tuple[str, bool]:
    if original_span and original_span in text:
        return text.replace(original_span, suggested_span, 1), True
    return text, False


# ------------------------------------------------------------------
# 7. Interactive PyVis Network Renderer (with 1-Hop Filter)
# ------------------------------------------------------------------
def filter_1hop_subgraph(
    nodes: list[dict[str, str]],
    edges: list[dict[str, str]],
    center_id: str | None,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if not center_id or center_id == "전체 보기":
        return nodes, edges

    neighbor_ids = {center_id}
    filtered_edges: list[dict[str, str]] = []
    for edge in edges:
        src = edge.get("source")
        tgt = edge.get("target")
        if src == center_id or tgt == center_id:
            filtered_edges.append(edge)
            if src:
                neighbor_ids.add(src)
            if tgt:
                neighbor_ids.add(tgt)

    filtered_nodes = [n for n in nodes if n.get("id") in neighbor_ids]
    return filtered_nodes, filtered_edges


def render_pyvis_graph(
    nodes: list[dict[str, str]],
    edges: list[dict[str, str]],
    isolated_ids: set[str],
    attacked_only_ids: set[str],
    center_id: str | None = None,
) -> str:
    net = Network(
        height="540px",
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

        border_width = 4 if center_id and nid == center_id else 1
        net.add_node(
            nid,
            label=label,
            title=text,
            color=color,
            shape=shape,
            borderWidth=border_width,
        )

    for edge in edges:
        rel = edge.get("relation", "Support")
        edge_color = "#059669" if rel == "Support" else "#dc2626"
        net.add_edge(edge["source"], edge["target"], label=rel, color=edge_color, arrows="to")

    net.repulsion(node_distance=210, spring_length=220)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".html") as tmp:
        net.save_graph(tmp.name)
        tmp_path = tmp.name

    try:
        with open(tmp_path, "r", encoding="utf-8") as f:
            return f.read()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


def execute_audit(text: str, model_name: str, keep_baseline: bool = False) -> None:
    clean_text = text.strip()
    nodes, edges = run_argument_mining(clean_text, model_name)
    analysis = analyze_argument_graph(nodes, edges)

    prev = st.session_state.get("audit_data")
    if keep_baseline and prev and prev.get("baseline"):
        baseline = prev["baseline"]
    elif prev:
        baseline = {
            "isolated_count": len(prev.get("isolated", [])),
            "attacked_only_count": len(prev.get("attacked_only", [])),
            "support_count": sum(1 for e in prev.get("edges", []) if e.get("relation") == "Support"),
        }
    else:
        baseline = None

    prev_polish = prev.get("polish") if prev else None

    st.session_state["audit_data"] = {
        "essay_text": clean_text,
        "polished_text": clean_text,
        "nodes": nodes,
        "edges": edges,
        "edge_counts": analysis["edge_counts"],
        "isolated": analysis["isolated"],
        "attacked_only": analysis["attacked_only"],
        "supported": analysis["supported"],
        "isolated_ids": list(analysis["isolated_ids"]),
        "attacked_only_ids": list(analysis["attacked_only_ids"]),
        "evidence_cache": prev.get("evidence_cache", {}) if prev else {},
        "draft_cache": prev.get("draft_cache", {}) if prev else {},
        "polish": prev_polish,
        "issue_decisions": prev.get("issue_decisions", {}) if prev else {},
        "baseline": baseline,
    }


# ------------------------------------------------------------------
# 8. Sidebar Configuration
# ------------------------------------------------------------------
with st.sidebar:
    st.header("모델 및 DB 설정")
    llm_model = st.text_input(
        "Gemini 논증 추출 모델",
        value=str(st.secrets.get("GEMINI_LLM_MODEL", "gemini-helium")),
    )
    embed_model = st.text_input(
        "Gemini 임베딩 모델",
        value=str(st.secrets.get("GEMINI_EMBED_MODEL", "text-embedding-004")),
    )
    pinecone_namespace = st.text_input(
        "Pinecone Namespace (선택)",
        value=str(st.secrets.get("PINECONE_NAMESPACE", "")),
    )
    top_k = st.slider("추천 판례/조문 수 (top_k)", min_value=1, max_value=10, value=3)

    st.divider()
    title_key = st.text_input("메타데이터 제목 키", value="title")
    body_key = st.text_input("메타데이터 본문 키", value="text")
    exclude_footnotes = st.checkbox("분석 시 각주/참고문헌 분리", value=True)
    polish_max_chars = st.slider("교정 검토 최대 글자 수", min_value=2000, max_value=20000, value=9000, step=1000)

    st.divider()
    if st.button("로그아웃", use_container_width=True):
        st.session_state["auth_ok"] = False
        st.rerun()


# ------------------------------------------------------------------
# 9. Main UI
# ------------------------------------------------------------------
st.title("논증 구조 진단기 (Argument Mining Auditor)")
st.caption("점수 대신 고립된 주장 탐지, Pinecone 법률 근거 보강, BriefCatch 스타일 문단별 교정 큐(Accept/Ignore)를 제공합니다.")

sample_essay = (
    "EU DSM 지침은 텍스트 및 데이터 마이닝(TDM) 예외를 명시하고 있다. "
    "따라서 현행 저작권법의 기술적 보호조치 규정은 AI 학습을 과도하게 제약한다. "
    "반면 권리자 단체는 무단 크롤링으로 인한 창작 생태계 위축을 우려한다. "
    "결론적으로 모든 AI 모델의 학습 데이터셋은 전면 공개되어야 한다."
)

col_btn1, _ = st.columns([1, 5])
with col_btn1:
    if st.button("샘플 입력"):
        st.session_state["essay_input"] = sample_essay

essay_text = st.text_area(
    "분석할 에세이 텍스트",
    key="essay_input",
    height=170,
    placeholder="여기에 분석할 에세이 또는 반박 서면 초안을 입력하세요...",
)

if st.button("논증 구조 분석 실행", type="primary"):
    if not essay_text or not essay_text.strip():
        st.warning("분석할 텍스트를 먼저 입력하세요.")
    else:
        body_text, footnotes_text = separate_footnotes(essay_text) if exclude_footnotes else (essay_text.strip(), "")
        if exclude_footnotes and footnotes_text:
            st.caption(f"각주/참고문헌 {len(footnotes_text):,}자를 본문 논증 추출에서 분리했습니다.")
        try:
            with st.spinner("Gemini로 논증 구조를 분석하는 중..."):
                execute_audit(body_text, llm_model.strip(), keep_baseline=False)
        except Exception as exc:
            st.error(f"분석 중 오류가 발생했습니다: {exc}")

if "audit_data" in st.session_state:
    data = st.session_state["audit_data"]
    nodes = data["nodes"]
    edges = data["edges"]
    edge_counts = data.get("edge_counts", {})
    isolated = data["isolated"]
    attacked_only = data["attacked_only"]
    isolated_ids = set(data["isolated_ids"])
    attacked_only_ids = set(data["attacked_only_ids"])
    evidence_cache = data.setdefault("evidence_cache", {})
    draft_cache = data.setdefault("draft_cache", {})
    baseline = data.get("baseline")

    support_count = sum(1 for e in edges if e.get("relation") == "Support")
    polish_payload = data.get("polish") or {}
    polish_issues = polish_payload.get("issues", [])
    decisions = data.get("issue_decisions", {})
    pending_issues = sum(
        1 for i in polish_issues if decisions.get(i.get("id", ""), "pending") == "pending"
    )

    iso_delta = f"{len(isolated) - baseline['isolated_count']:+d}" if baseline else None
    sup_delta = f"{support_count - baseline['support_count']:+d}" if baseline else None
    atk_delta = (
        f"{len(attacked_only) - baseline['attacked_only_count']:+d}"
        if baseline and "attacked_only_count" in baseline
        else None
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Claim 수", sum(1 for n in nodes if n.get("type") == "Claim"))
    m2.metric("Support 연결", support_count, delta=sup_delta, delta_color="normal")
    m3.metric("고립 주장", len(isolated), delta=iso_delta, delta_color="inverse")
    m4.metric("반박만 있는 주장", len(attacked_only), delta=atk_delta, delta_color="inverse")
    m5.metric("대기 중 교정 포인트", pending_issues if polish_payload else "미실행")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🚨 고립된 주장 & 법률 검색",
        "✍️ 초안 다듬기 (BriefCatch)",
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
                c_a, c_b = st.columns([1, 1])
                with c_a:
                    if st.button(f"🔍 Pinecone 보강 근거 검색 ({nid})", key=f"search_{nid}"):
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
                with c_b:
                    if nid in evidence_cache and evidence_cache[nid]:
                        if st.button(f"📝 보강 문단 초안 생성 ({nid})", key=f"draft_{nid}"):
                            try:
                                with st.spinner("보강 문단 초안 작성 중..."):
                                    draft_cache[nid] = draft_reinforcement_paragraph(
                                        claim_text=item["text"],
                                        matches=evidence_cache[nid],
                                        title_key=title_key,
                                        body_key=body_key,
                                        model_name=llm_model.strip(),
                                    )
                            except Exception as exc:
                                st.error(f"초안 생성 실패: {exc}")

                if nid in evidence_cache:
                    matches = evidence_cache[nid]
                    if not matches:
                        st.info("유사한 법률 자료를 찾지 못했습니다.")
                    else:
                        for idx, match in enumerate(matches, start=1):
                            meta = match.get("metadata", {}) or {}
                            doc_title = meta.get(title_key) or meta.get("source") or match.get("id")
                            doc_body = meta.get(body_key) or meta.get("chunk") or str(meta)
                            st.markdown(f"**{idx}. {doc_title}** (score: `{match.get('score', 0.0):.4f}`)")
                            st.caption(str(doc_body)[:500] + ("..." if len(str(doc_body)) > 500 else ""))

                if nid in draft_cache and draft_cache[nid]:
                    st.markdown("**보강 문단 초안**")
                    st.info(draft_cache[nid])

        for item in attacked_only:
            nid = item["id"]
            with st.warning(f"**[{nid}] 반박만 연결된 주장:** {item['text']}"):
                st.write("지지(Support) 전제가 없어 반론에 취약합니다.")

    with tab2:
        working_text = data.get("polished_text", data["essay_text"])
        paragraphs = split_paragraphs(working_text)

        accepted_count = sum(1 for v in decisions.values() if v == "accepted")
        ignored_count = sum(1 for v in decisions.values() if v == "ignored")

        c1, c2, c3 = st.columns(3)
        c1.metric("발견된 포인트", len(polish_issues))
        c2.metric("반영됨 (Accept)", accepted_count)
        c3.metric("보류됨 (Ignore)", ignored_count)

        scope = st.radio("검토 범위", ["전체 문서", "특정 문단"], horizontal=True)
        selected_p_idx = 0
        if scope == "특정 문단" and paragraphs:
            selected_p_idx = st.selectbox(
                "대상 문단 선택",
                options=list(range(len(paragraphs))),
                format_func=lambda i: f"문단 {i}: {paragraphs[i][:60]}...",
            )

        if st.button("교정 포인트 분석 실행", type="primary"):
            try:
                with st.spinner("BriefCatch 스타일 교정 포인트 추출 중..."):
                    polish_res = run_draft_polish(
                        text=working_text,
                        model_name=llm_model.strip(),
                        scope=scope,
                        paragraph_idx=selected_p_idx,
                        max_chars=polish_max_chars,
                    )
                data["polish"] = polish_res
                data["issue_decisions"] = {}
                st.rerun()
            except Exception as exc:
                st.error(f"교정 분석 실패: {exc}")

        if polish_payload.get("error"):
            st.warning(f"구조화 응답 파싱 경고: {polish_payload['error']}")
        if polish_payload.get("truncated"):
            st.caption(f"긴 원문이라 앞 {polish_max_chars:,}자 기준으로 교정 포인트를 추출했습니다. 특정 문단 선택을 권장합니다.")
        if polish_payload and not polish_issues:
            st.info("교정 포인트가 0건으로 반환되었습니다. '특정 문단'을 선택하거나 사이드바의 교정 최대 글자 수를 조정해 다시 실행해 보세요.")
            if polish_payload.get("raw_preview"):
                with st.expander("모델 원시 응답 미리보기"):
                    st.code(polish_payload["raw_preview"])

        sev_filter = st.multiselect(
            "심각도 필터",
            options=["High", "Medium", "Low"],
            default=["High", "Medium", "Low"],
        )
        cat_filter = st.multiselect(
            "유형 필터",
            options=["Overclaim", "RebuttalGap", "Structure", "Clarity", "CitationCue"],
            default=["Overclaim", "RebuttalGap", "Structure", "Clarity", "CitationCue"],
        )

        if polish_issues:
            filtered_issues = [
                i for i in polish_issues
                if i.get("severity", "Medium") in sev_filter
                and i.get("category", "Clarity") in cat_filter
            ]
            for issue in filtered_issues:
                iid = issue.get("id", "ISS")
                state = decisions.get(iid, "pending")
                badge = {"accepted": "✅ Accept", "ignored": "⏭️ Ignore"}.get(state, "⏳ 대기")
                with st.container(border=True):
                    st.markdown(
                        f"**[{iid}]** 문단 `{issue.get('paragraph_index', 0)}` · "
                        f"`{issue.get('category')}` · 심각도 `{issue.get('severity')}` · {badge}"
                    )
                    st.caption(issue.get("rationale", ""))
                    col_orig, col_sugg = st.columns(2)
                    col_orig.text_area("원문 구간", value=issue.get("original_span", ""), height=75, disabled=True, key=f"orig_{iid}")
                    col_sugg.text_area("수정 제안", value=issue.get("suggested_span", ""), height=75, disabled=True, key=f"sugg_{iid}")

                    b1, b2, _ = st.columns([1, 1, 4])
                    if b1.button("Accept", key=f"acc_{iid}"):
                        updated, ok = apply_issue_to_text(
                            data["polished_text"],
                            issue.get("original_span", ""),
                            issue.get("suggested_span", ""),
                        )
                        decisions[iid] = "accepted"
                        if ok:
                            data["polished_text"] = updated
                            st.rerun()
                        else:
                            st.warning("원문과 공백/구두점이 달라 자동 치환하지 못했습니다. 수정 제안을 복사해 반영하세요.")
                    if b2.button("Ignore", key=f"ign_{iid}"):
                        decisions[iid] = "ignored"
                        st.rerun()

        st.divider()
        st.markdown("**반영 중인 초안 (수정 가능)**")
        edited_draft = st.text_area("초안 편집기", value=data["polished_text"], height=180, key="draft_editor")
        data["polished_text"] = edited_draft

        r1, r2, r3 = st.columns(3)
        if r1.button("🔄 다듬어진 초안으로 논증 재감사"):
            try:
                with st.spinner("재감사 중..."):
                    execute_audit(edited_draft, llm_model.strip(), keep_baseline=True)
                st.rerun()
            except Exception as exc:
                st.error(f"재감사 실패: {exc}")
        if r2.button("↩️ 최초 분석 본문으로 복원"):
            data["polished_text"] = data["essay_text"]
            data["issue_decisions"] = {}
            st.rerun()
        with r3:
            st.download_button(
                "다듬어진 초안 TXT 다운로드",
                data=edited_draft.encode("utf-8"),
                file_name="polished_essay.txt",
                mime="text/plain",
            )

    with tab3:
        if nodes:
            node_options = ["전체 보기"] + [
                f"{n['id']} ({n.get('type', 'Node')}, in_sup={edge_counts.get(n['id'], {}).get('in_support', 0)}, in_atk={edge_counts.get(n['id'], {}).get('in_attack', 0)})"
                for n in nodes
            ]
            selected_node_label = st.selectbox("1-hop 중심 노드 필터", options=node_options)
            center_id = "전체 보기" if selected_node_label == "전체 보기" else selected_node_label.split(" ", 1)[0]

            view_nodes, view_edges = filter_1hop_subgraph(nodes, edges, center_id)
            st.caption(f"표시 중: 노드 {len(view_nodes)}개 · 엣지 {len(view_edges)}개")

            html_graph = render_pyvis_graph(
                view_nodes,
                view_edges,
                isolated_ids,
                attacked_only_ids,
                center_id=None if center_id == "전체 보기" else center_id,
            )
            components.html(html_graph, height=560, scrolling=True)
        else:
            st.info("시각화할 노드가 없습니다.")

    with tab4:
        st.caption(f"추출 요약: 노드 {len(nodes)}개 · 엣지 {len(edges)}개")
        try:
            if nodes:
                df_nodes = pd.DataFrame(nodes)

                def _status(nid: str) -> str:
                    if nid in isolated_ids:
                        return "Isolated"
                    if nid in attacked_only_ids:
                        return "AttackedOnly"
                    return "Connected"

                df_nodes["status"] = df_nodes["id"].apply(_status)
                df_nodes["in_support"] = df_nodes["id"].map(
                    lambda x: int(edge_counts.get(x, {}).get("in_support", 0))
                )
                df_nodes["in_attack"] = df_nodes["id"].map(
                    lambda x: int(edge_counts.get(x, {}).get("in_attack", 0))
                )
                df_nodes["out_links"] = df_nodes["id"].map(
                    lambda x: int(edge_counts.get(x, {}).get("out_links", 0))
                )
                st.markdown("**노드 표**")
                st.dataframe(df_nodes, use_container_width=True, hide_index=True)
            else:
                st.info("추출된 노드가 없습니다.")

            st.markdown("**엣지 표**")
            if edges:
                df_edges = pd.DataFrame(edges)
                st.dataframe(df_edges, use_container_width=True, hide_index=True)
            else:
                st.info("추출된 엣지가 없습니다.")
        except Exception as exc:
            st.error(f"노드/엣지 표 렌더링 오류: {exc}") 

            df_nodes["in_support"] = df_nodes["id"].map(lambda x: edge_counts.get(x, {}).get("in_support", 0))
            df_nodes["in_attack"] = df_nodes["id"].map(lambda x: edge_counts.get(x, {}).get("in_attack", 0))
            df_nodes["out_links"] = df_nodes["id"].map(lambda x: edge_counts.get(x, {}).get("out_links", 0))

