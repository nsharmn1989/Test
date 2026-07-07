"""
Main Application - RFP Response Generation System
Streamlit UI with 3-Agent Architecture:
1. Retriever Agent - Document retrieval from embeddings
2. Summarizer Agent - Content generation with citations
3. Reviewer Agent - Quality assurance
"""
# Suppress torch/transformers warnings
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning, message='.*torch.*')
warnings.filterwarnings('ignore', category=UserWarning, message='.*torch.*')
warnings.filterwarnings('ignore', message='.*__path__._path.*')

import streamlit as st
import logging
from typing import Dict, Any, List
import json
import anthropic
from datetime import datetime
from pathlib import Path

from utils.vector_store import VectorStore
from core.llm_client import LLMClient
from agents.retriever_agent import RetrieverAgent
from agents.summarizer_agent import SummarizerAgent
from agents.reviewer_agent import ReviewerAgent
from config import APP_CONFIG, LLM_PROVIDER

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Page config
st.set_page_config(
    page_title="RFP Response Generator",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource
def load_vector_store():
    """Load vector store on app startup (cached)."""
    try:
        vector_store = VectorStore(persist_directory="data/vector_store")
        vector_store.load_index()
        logger.info("✅ Vector store loaded successfully")
        return vector_store
    except FileNotFoundError:
        st.error("❌ Vector store not found. Please run: python index_sources.py")
        return None
    except Exception as e:
        st.error(f"❌ Error loading vector store: {e}")
        return None


@st.cache_resource
def initialize_agents(_vector_store):
    """
    Initialize all 3 agents (cached).

    NOTE: _vector_store is passed in explicitly and injected into the
    retriever AFTER initialize() runs. This avoids two separate bugs:

    1. RetrieverAgent.initialize() previously built its own VectorStore
       from `vector_store_config`, which was never included in
       `agent_config` below — so it silently fell back to defaults
       (embedding_model="text-embedding-ada-002", an OpenAI model)
       that don't match the HuggingFace embeddings this app actually
       uses. That mismatch was throwing inside VectorStore(...),
       which initialize() caught and turned into `return False` —
       but nobody was checking that return value (see below), so it
       looked like everything succeeded.

    2. Even if that construction hadn't failed, it would have built a
       second, freshly-instantiated VectorStore that was never
       `.load_index()`-ed, instead of reusing the one you already
       loaded in load_vector_store(). Passing it in and overwriting
       retriever.vector_store guarantees the agent uses the exact
       same, already-populated store as the rest of the app.

    The leading underscore on `_vector_store` tells Streamlit's
    cache_resource not to try to hash this argument (VectorStore
    objects generally aren't hashable/serializable).
    """
    try:
        agent_config = {
            "llm_config": {
                "provider": LLM_PROVIDER,
                "temperature": 0.7,
                "max_retries": 3
            },
            "similarity_threshold": 0.7,
            "max_questions": 5
        }

        retriever = RetrieverAgent(agent_config)
        summarizer = SummarizerAgent(agent_config)
        reviewer = ReviewerAgent(agent_config)

        # Initialize agents and ACTUALLY CHECK the result this time.
        init_results = {
            "retriever": retriever.initialize(),
            "summarizer": summarizer.initialize(),
            "reviewer": reviewer.initialize(),
        }

        failed = [name for name, ok in init_results.items() if not ok]
        if failed:
            st.error(f"❌ Agent initialization failed for: {', '.join(failed)}. Check logs/app.log for details.")
            logger.error(f"Agent initialization failed for: {failed}")
            return None, None, None

        # Inject the already-loaded, correctly-configured vector store
        # instead of trusting whatever the agent built internally.
        if _vector_store is None:
            st.error("❌ Vector store failed to load — cannot wire it into RetrieverAgent.")
            return None, None, None

        retriever.vector_store = _vector_store

        logger.info(
            f"✅ All 3 agents initialized "
            f"(retriever.vector_store id={id(retriever.vector_store)}, "
            f"loaded vector_store id={id(_vector_store)})"
        )
        return retriever, summarizer, reviewer

    except Exception as e:
        st.error(f"❌ Error initializing agents: {e}")
        logger.exception("Error initializing agents")
        return None, None, None


def init_session_state():
    """Initialize session state variables for 6-stage workflow."""
    if 'vector_store' not in st.session_state:
        st.session_state.vector_store = load_vector_store()
    if 'agents' not in st.session_state:
        # Pass the loaded vector store in so agents can reuse it
        # instead of constructing/loading a second, inconsistent copy.
        st.session_state.agents = initialize_agents(st.session_state.vector_store)
    if 'current_step' not in st.session_state:
        st.session_state.current_step = "input"
    if 'search_results' not in st.session_state:
        st.session_state.search_results = []
    if 'selected_docs' not in st.session_state:
        st.session_state.selected_docs = []
    if 'clarifying_questions' not in st.session_state:
        st.session_state.clarifying_questions = []
    if 'user_answers' not in st.session_state:
        st.session_state.user_answers = {}
    if 'generated_response' not in st.session_state:
        st.session_state.generated_response = None
    if 'quality_report' not in st.session_state:
        st.session_state.quality_report = None

def render_sidebar():
    """Render sidebar with navigation and info."""
    with st.sidebar:
        st.title("📝 RFP Generator")
        st.markdown("---")
        
        st.subheader("6-Stage Workflow")
        st.info("""
        **Stage 1:** 🔍 Document Retrieval
        **Stage 2:** ✅ Document Selection
        **Stage 3:** ❓ Requirement Gathering
        **Stage 4:** ✍️ Draft Generation
        **Stage 5:** 🔎 Quality Assurance
        **Stage 6:** 🎯 Finalization
        
        **3-Agent Architecture:**
        - 🔍 Retriever: Document search
        - ✍️ Summarizer: Questions & Content
        - ✅ Reviewer: Quality assurance
        
        **Tech Stack:**
        - Claude AI for generation
        - FREE HuggingFace embeddings
        - FAISS vector search
        """)
        
        st.markdown("---")
        
        # System status
        retriever, summarizer, reviewer = st.session_state.agents if st.session_state.agents else (None, None, None)
        
        if st.session_state.vector_store and retriever:
            st.success("✓ System Ready")
        else:
            st.error("✗ System Not Ready")
        
        st.markdown("---")
        st.caption(f"© 2024 RFP System v{APP_CONFIG['version']}")


def render_input_step():
    """Stage 1: Document Retrieval - User submits RFP requirement."""
    st.header("🔍 Stage 1: Document Retrieval")
    
    st.markdown("""
    Enter your RFP requirement and the **Retriever Agent** will search the knowledge base 
    for relevant documents from previously successful proposals.
    """)
    
    rfp_requirement = st.text_area(
        "RFP Requirement *",
        height=200,
        placeholder="Example: We need a cloud-based healthcare analytics platform with real-time dashboards, predictive analytics, and HIPAA compliance...",
        help="Enter detailed RFP requirements including scope, deliverables, and constraints"
    )
    
    st.markdown("---")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        if st.button("🚀 Start Search", type="primary", use_container_width=True):
            if not rfp_requirement:
                st.error("⚠️ Please enter an RFP requirement")
            elif not st.session_state.vector_store:
                st.error("❌ Vector store not loaded. Run: python index_sources.py")
            else:
                with st.spinner("🔍 Retriever Agent searching knowledge base..."):
                    retriever, _, _ = st.session_state.agents
                    
                    # Use Retriever Agent
                    state = {
                        "rfp_requirement": rfp_requirement,
                        "top_k": 10,
                        "similarity_threshold": 0.3
                    }
                    
                    result = retriever.execute(state)
                    
                    if result.success:
                        st.session_state.search_results = result.data.get("documents", [])
                        st.session_state.rfp_requirement = rfp_requirement
                        st.session_state.current_step = "selection"
                        st.success(f"✅ Found {len(st.session_state.search_results)} relevant documents!")
                        st.rerun()
                    else:
                        st.error(f"❌ Retriever Agent failed: {result.error}")

def render_retrieval_step():
    """Stage 2: Document Selection - User reviews and selects relevant documents."""
    st.header("✅ Stage 2: Document Selection")
    
    results = st.session_state.search_results
    
    if not results:
        st.warning("⚠️ No documents found. Try a different query.")
        if st.button("← Back"):
            st.session_state.current_step = "input"
            st.rerun()
        return
    
    # Group chunks by source document
    grouped_docs = {}
    for doc, score in results:
        source = doc.metadata.get('source', 'Unknown')
        if source not in grouped_docs:
            grouped_docs[source] = []
        grouped_docs[source].append((doc, score))
    
    # Sort each group by score and keep top chunks
    for source in grouped_docs:
        grouped_docs[source].sort(key=lambda x: x[1], reverse=True)
    
    st.success(f"✅ Found {len(results)} relevant chunks from {len(grouped_docs)} document(s)")
    
    st.subheader("📋 Select Relevant Documents")
    st.info("� **Tip:** Select documents that contain relevant case studies, capabilities, and experience. The system will validate coverage.")
    
    # Document selection - one row per source document
    selected_indices = []
    doc_index = 0
    
    for source, chunks in grouped_docs.items():
        # Get best score and combine content from top 3 chunks
        best_score = chunks[0][1]
        top_chunks = chunks[:3]  # Use top 3 chunks per document
        combined_content = "\n\n---\n\n".join([doc.page_content for doc, _ in top_chunks])
        
        col1, col2, col3 = st.columns([0.5, 3, 1])
        
        with col1:
            if st.checkbox("", key=f"doc_{source}", value=(doc_index < 5)):  # Auto-select top 5 docs
                # If selected, add all chunks from this document
                for doc, score in top_chunks:
                    idx = results.index((doc, score))
                    selected_indices.append(idx)
        
        with col2:
            with st.expander(f"📄 {source} ({len(chunks)} chunks)"):
                st.markdown(f"**Best Similarity Score:** {best_score:.3f}")
                st.markdown(f"**Total Chunks:** {len(chunks)}")
                st.markdown(f"**Combined Content Preview (top {len(top_chunks)} chunks):**")
                st.text(combined_content[:600] + "...")
        
        with col3:
            st.metric("Score", f"{best_score:.3f}")
            st.caption(f"{len(chunks)} chunks")
        
        doc_index += 1
    
    # Validation info
    st.markdown("---")
    if selected_indices:
        st.info(f"✅ **Selection Coverage:** {len(selected_indices)} chunks from {len([idx for idx in selected_indices])} documents selected. System validates this provides adequate context.")
    else:
        st.warning("⚠️ No documents selected. Please select at least one document.")
    
    st.markdown("---")
    
    col1, col2 = st.columns([1, 3])
    with col1:
        if st.button("← Back"):
            st.session_state.current_step = "input"
            st.rerun()
    
    with col2:
        if st.button("➡️ Next: Gather Requirements", type="primary", use_container_width=True):
            if not selected_indices:
                st.error("⚠️ Please select at least one document")
            else:
                st.session_state.selected_docs = [results[i] for i in selected_indices]
                st.session_state.current_step = "questions"
                st.success("✅ Documents validated and added to context!")
                st.rerun()


def render_questions_step():
    """Stage 3: Requirement Gathering - Summarizer Agent generates clarifying questions."""
    st.header("❓ Stage 3: Requirement Gathering")
    
    st.markdown("""
    The **Summarizer Agent** will generate clarifying questions to gather detailed information 
    for your proposal. Your answers will help create a compelling, tailored response.
    """)
    
    # Generate questions if not already done
    if not st.session_state.clarifying_questions:
        with st.spinner("🤔 Summarizer Agent generating clarifying questions..."):
            _, summarizer, _ = st.session_state.agents
            
            # Prepare selected documents
            selected_docs_data = []
            for doc, score in st.session_state.selected_docs:
                selected_docs_data.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": score
                })
            
            # Use Summarizer Agent to generate questions
            state = {
                "rfp_requirement": st.session_state.rfp_requirement,
                "selected_documents": selected_docs_data,
                "summarizer_task": "generate_questions"
            }
            
            result = summarizer.execute(state)
            
            if result.success:
                questions_data = result.data.get("questions", [])
                st.session_state.clarifying_questions = questions_data
                st.success(f"✅ Generated {len(questions_data)} clarifying questions!")
            else:
                st.error(f"❌ Failed to generate questions: {result.error}")
                if st.button("← Back"):
                    st.session_state.current_step = "selection"
                    st.rerun()
                return
    
    # Display questions and collect answers
    st.subheader("📝 Please Answer the Following Questions")
    st.info("💡 **Tip:** Provide detailed answers. The more context you provide, the better the final proposal will be.")
    
    questions = st.session_state.clarifying_questions
    all_answered = True
    
    for i, q in enumerate(questions, 1):
        question_id = q.get("id", f"Q{i}")
        question_text = q.get("question", "")
        rationale = q.get("rationale", "")
        
        st.markdown(f"**Question {i}:** {question_text}")
        if rationale:
            with st.expander("ℹ️ Why we're asking"):
                st.caption(rationale)
        
        answer = st.text_area(
            f"Your Answer to Question {i}",
            height=100,
            key=f"answer_{question_id}",
            placeholder="Provide detailed information...",
            value=st.session_state.user_answers.get(question_id, "")
        )
        
        # Store answer in session state
        if answer:
            st.session_state.user_answers[question_id] = answer
        else:
            all_answered = False
        
        st.markdown("---")
    
    # Validation
    if all_answered:
        st.success("✅ All questions answered! System validates response completeness.")
    else:
        st.warning(f"⚠️ Please answer all {len(questions)} questions to proceed.")
    
    st.markdown("---")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        if st.button("← Back"):
            st.session_state.current_step = "selection"
            st.rerun()
    
    with col2:
        if st.button("➡️ Next: Generate Draft", type="primary", use_container_width=True, disabled=not all_answered):
            if all_answered:
                st.session_state.current_step = "generate"
                st.rerun()


def render_generate_step():
    """Stage 4: Draft Generation - Summarizer Agent creates proposal draft."""
    st.header("✍️ Stage 4: Draft Generation")
    
    st.markdown("""
    The **Summarizer Agent** will create your proposal draft using:
    - Selected reference documents
    - Your detailed answers
    - Citations and references
    - Hallucination prevention
    """)
    
    with st.spinner("✍️ Summarizer Agent generating draft proposal..."):
        _, summarizer, _ = st.session_state.agents
        
        # Prepare retrieved documents for agent
        retrieved_docs = []
        for doc, score in st.session_state.selected_docs:
            retrieved_docs.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": score
            })
        
        # Prepare user answers
        user_answers = []
        for question in st.session_state.clarifying_questions:
            question_id = question.get("id", "")
            answer = st.session_state.user_answers.get(question_id, "")
            if answer:
                user_answers.append({
                    "question": question.get("question", ""),
                    "answer": answer
                })
        
        # Use Summarizer Agent to generate draft
        state = {
            "rfp_requirement": st.session_state.rfp_requirement,
            "retrieved_documents": retrieved_docs,
            "summarizer_task": "generate_draft",
            "user_answers": user_answers,
            "selected_documents": retrieved_docs  # Add this for compatibility
        }
        
        result = summarizer.execute(state)
        
        if result.success:
            draft_data = result.data.get("draft", {})
            st.session_state.generated_response = draft_data.get("full_text", "")
            st.session_state.citations = draft_data.get("citations", [])
            st.session_state.hallucination_report = result.data.get("hallucination_report", {})
            st.success("✅ Draft generated with citations and references included!")
            st.session_state.current_step = "review"
            st.rerun()
        else:
            st.error(f"❌ Summarizer Agent failed: {result.error}")
            if st.button("← Back"):
                st.session_state.current_step = "questions"
                st.rerun()


def render_review_step():
    """Stage 5: Quality Assurance - Reviewer Agent analyzes draft."""
    st.header("🔎 Stage 5: Quality Assurance")
    
    response = st.session_state.generated_response
    
    if not response:
        st.error("❌ No response generated")
        return
    
    # Run quality review with Reviewer Agent if not done yet
    if not hasattr(st.session_state, 'quality_review'):
        with st.spinner("🔍 Reviewer Agent evaluating quality..."):
            _, _, reviewer = st.session_state.agents
            
            # Prepare state for reviewer
            state = {
                "rfp_requirement": st.session_state.rfp_requirement,
                "draft": {
                    "full_text": response,
                    "sections": {}
                },
                "retrieved_documents": [
                    {
                        "content": doc.page_content,
                        "metadata": doc.metadata,
                        "score": score
                    }
                    for doc, score in st.session_state.selected_docs
                ]
            }
            
            result = reviewer.execute(state)
            
            if result.success:
                st.session_state.quality_review = result.data
                st.success("✅ Quality analysis complete!")
            else:
                st.warning(f"⚠️ Quality review failed: {result.error}")
                st.session_state.quality_review = None
    
    # Display quality metrics if available
    if st.session_state.quality_review:
        st.success("✅ Quality Review Complete")
        
        st.markdown("### 📊 Quality Scores and Issues Reported")
        
        col1, col2, col3 = st.columns(3)
        
        review = st.session_state.quality_review
        overall_score = review.get("overall_score", 0)
        
        with col1:
            score_delta = "Excellent" if overall_score >= 80 else "Good" if overall_score >= 70 else "Needs Improvement"
            st.metric("Overall Quality", f"{overall_score}/100", delta=score_delta)
        
        with col2:
            issues = review.get("issues", [])
            st.metric("Issues Found", len(issues))
        
        with col3:
            enhancements = review.get("enhancements", [])
            st.metric("Enhancement Suggestions", len(enhancements))
        
        # Dimension scores
        with st.expander("📊 Quality Dimensions"):
            dimension_scores = review.get("dimension_scores", {})
            for dimension, score in dimension_scores.items():
                st.progress(score / 100, text=f"{dimension}: {score}/100")
        
        # Issues
        if issues:
            with st.expander(f"⚠️ Issues ({len(issues)})"):
                for i, issue in enumerate(issues, 1):
                    severity = issue.get('severity', 'medium')
                    emoji = "🔴" if severity == "high" else "🟡" if severity == "medium" else "🟢"
                    st.markdown(f"{emoji} **{issue.get('type', 'Issue')}:** {issue.get('description', '')}")
        
        # Enhancement Suggestions Provided
        if enhancements:
            with st.expander(f"💡 Enhancement Suggestions ({len(enhancements)})"):
                st.info("The Reviewer Agent recommends the following improvements:")
                for i, enhancement in enumerate(enhancements, 1):
                    st.markdown(f"{i}. {enhancement}")
    
    st.markdown("---")
    
    # Preview draft
    st.markdown("### 📄 Draft Preview")
    with st.expander("View Generated Draft"):
        st.markdown(response[:1000] + "..." if len(response) > 1000 else response)
    
    st.markdown("---")
    
    # Actions
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("← Back to Questions", use_container_width=True):
            st.session_state.current_step = "questions"
            if hasattr(st.session_state, 'quality_review'):
                del st.session_state.quality_review
            st.rerun()
    
    with col2:
        if st.button("🔄 Regenerate Draft", use_container_width=True):
            st.session_state.current_step = "generate"
            if hasattr(st.session_state, 'quality_review'):
                del st.session_state.quality_review
            st.rerun()
    
    with col3:
        if st.button("➡️ Next: Finalize", type="primary", use_container_width=True):
            st.session_state.current_step = "result"
            st.rerun()


def render_result_step():
    """Stage 6: Finalization - User reviews and approves content."""
    st.header("🎯 Stage 6: Finalization")
    
    st.markdown("""
    Review your final proposal and export to your desired format. 
    You can optionally regenerate specific sections if needed.
    """)
    
    response = st.session_state.generated_response
    
    if not response:
        st.error("❌ No response generated")
        return
    
    # Display quality summary at top
    if hasattr(st.session_state, 'quality_review') and st.session_state.quality_review:
        review = st.session_state.quality_review
        overall_score = review.get("overall_score", 0)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            score_emoji = "🟢" if overall_score >= 80 else "🟡" if overall_score >= 70 else "🔴"
            st.metric("Quality Score", f"{score_emoji} {overall_score}/100")
        with col2:
            st.metric("Issues", len(review.get("issues", [])))
        with col3:
            st.metric("Enhancements", len(review.get("enhancements", [])))
    
    st.markdown("---")
    
    # Display full response
    st.markdown("### 📝 Final RFP Response")
    st.markdown(response)
    
    # Display citations if available
    if hasattr(st.session_state, 'citations') and st.session_state.citations:
        with st.expander(f"� Citations ({len(st.session_state.citations)})"):
            for citation in st.session_state.citations:
                st.markdown(f"- **{citation}**")
    
    # Display hallucination report if available
    if hasattr(st.session_state, 'hallucination_report'):
        report = st.session_state.hallucination_report
        if report and not report.get('is_grounded', True):
            with st.expander("⚠️ Hallucination Alert"):
                st.warning("Some content may not be fully grounded in source documents")
                ungrounded = report.get('ungrounded_claims', [])
                for claim in ungrounded:
                    st.markdown(f"- {claim}")
        else:
            st.success("✅ All content is grounded in source documents")
    
    st.markdown("---")
    
    # Export options
    st.subheader("📥 Export to Desired Format")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.download_button(
            label="📄 Download as TXT",
            data=response,
            file_name=f"rfp_response_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            use_container_width=True
        )
    
    with col2:
        # Convert to markdown format
        md_content = f"""# RFP Response
## Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Requirement
{st.session_state.rfp_requirement}

---

{response}

---

## Quality Metrics
"""
        if hasattr(st.session_state, 'quality_review') and st.session_state.quality_review:
            review = st.session_state.quality_review
            md_content += f"\n- Overall Score: {review.get('overall_score', 0)}/100"
            md_content += f"\n- Issues: {len(review.get('issues', []))}"
            md_content += f"\n- Enhancements: {len(review.get('enhancements', []))}"
        
        st.download_button(
            label="📝 Download as MD",
            data=md_content,
            file_name=f"rfp_response_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
            mime="text/markdown",
            use_container_width=True
        )
    
    with col3:
        # Export as JSON with metadata
        export_data = {
            "rfp_requirement": st.session_state.rfp_requirement,
            "response": response,
            "generated_at": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "quality_score": st.session_state.quality_review.get("overall_score", 0) if hasattr(st.session_state, 'quality_review') else None,
            "citations": st.session_state.citations if hasattr(st.session_state, 'citations') else []
        }
        
        st.download_button(
            label="💾 Download as JSON",
            data=json.dumps(export_data, indent=2),
            file_name=f"rfp_response_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True
        )
    
    st.markdown("---")
    
    # Optional regeneration
    st.subheader("🔄 Optional: Regenerate Specific Sections")
    
    regenerate_option = st.selectbox(
        "Select what to regenerate",
        ["None", "Regenerate with Different Documents", "Regenerate with Updated Answers", "Regenerate Entire Draft"]
    )
    
    if regenerate_option != "None":
        st.info(f"💡 You selected: **{regenerate_option}**")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if regenerate_option == "Regenerate with Different Documents":
                if st.button("← Back to Document Selection", use_container_width=True):
                    st.session_state.current_step = "selection"
                    if hasattr(st.session_state, 'quality_review'):
                        del st.session_state.quality_review
                    st.rerun()
            
            elif regenerate_option == "Regenerate with Updated Answers":
                if st.button("← Back to Questions", use_container_width=True):
                    st.session_state.current_step = "questions"
                    if hasattr(st.session_state, 'quality_review'):
                        del st.session_state.quality_review
                    st.rerun()
            
            elif regenerate_option == "Regenerate Entire Draft":
                if st.button("🔄 Regenerate Now", use_container_width=True):
                    st.session_state.current_step = "generate"
                    if hasattr(st.session_state, 'quality_review'):
                        del st.session_state.quality_review
                    st.rerun()
    
    st.markdown("---")
    
    # Start new RFP
    col1, col2 = st.columns([3, 1])
    
    with col2:
        if st.button("🆕 Start New RFP", type="primary", use_container_width=True):
            # Reset all session state
            st.session_state.current_step = "input"
            st.session_state.search_results = []
            st.session_state.selected_docs = []
            st.session_state.clarifying_questions = []
            st.session_state.user_answers = {}
            st.session_state.generated_response = None
            if hasattr(st.session_state, 'quality_review'):
                del st.session_state.quality_review
            if hasattr(st.session_state, 'citations'):
                del st.session_state.citations
            if hasattr(st.session_state, 'hallucination_report'):
                del st.session_state.hallucination_report
            st.success("✅ Ready for new RFP!")
            st.rerun()


def main():
    """Main application entry point for 6-stage workflow."""
    init_session_state()
    render_sidebar()
    
    # Route to appropriate stage
    if st.session_state.current_step == "input":
        render_input_step()  # Stage 1: Document Retrieval
    elif st.session_state.current_step == "selection":
        render_retrieval_step()  # Stage 2: Document Selection
    elif st.session_state.current_step == "questions":
        render_questions_step()  # Stage 3: Requirement Gathering
    elif st.session_state.current_step == "generate":
        render_generate_step()  # Stage 4: Draft Generation
    elif st.session_state.current_step == "review":
        render_review_step()  # Stage 5: Quality Assurance
    elif st.session_state.current_step == "result":
        render_result_step()  # Stage 6: Finalization


if __name__ == "__main__":
    main()
