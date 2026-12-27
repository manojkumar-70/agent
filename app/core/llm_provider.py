"""
Returns a LangChain BaseChatModel based on LLM_PROVIDER env var.
Falls back to DemoLLM (fully offline, deterministic) when provider=demo
or when no API key is set.
"""
from __future__ import annotations
import logging
import re
from typing import Any, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.core.config import (
    LLM_PROVIDER,
    OPENAI_API_KEY, OPENAI_MODEL,
    GOOGLE_API_KEY, GOOGLE_MODEL,
    GROQ_API_KEY, GROQ_MODEL,
    OLLAMA_BASE_URL, OLLAMA_MODEL,
)

logger = logging.getLogger(__name__)


# ─── Demo LLM ────────────────────────────────────────────────────────────────

class DemoLLM(BaseChatModel):
    """
    Fully deterministic, offline LLM for demonstration.
    Uses separated prompt (system) + user message routing so responses
    are specific to each question, not the full concatenated context.
    """

    model_name: str = "demo"

    @property
    def _llm_type(self) -> str:
        return "demo"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        # Separate system prompt from user message
        system_text = ""
        user_text = ""
        for m in messages:
            if not hasattr(m, "content"):
                continue
            cls = m.__class__.__name__
            if cls == "SystemMessage":
                system_text = m.content
            elif cls == "HumanMessage":
                user_text = m.content

        if not user_text and messages:
            user_text = messages[-1].content if hasattr(messages[-1], "content") else ""

        content = self._respond(system_text, user_text)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

    def _respond(self, system: str, user: str) -> str:
        s = system.lower()
        u = user.lower()

        # Determine which agent is calling based on system prompt keywords
        is_query_agent  = "query agent" in s or "classify" in s
        is_policy_agent = "policy agent" in s or "retrieved document passages" in s or "source passage" in s
        is_review_agent = "review agent" in s or "verdict" in s or "source passages" in s or "draft answer" in s

        # ── REVIEW AGENT ──────────────────────────────────────────────────────
        if is_review_agent:
            # Extract the student question from the user message
            m = re.search(r'student question:\s*(.+?)(?:\ndraft answer|\ncategory|\nretrieved|\nsource)', u, re.DOTALL)
            orig = m.group(1).strip() if m else u[:120]
            if "conflict" in orig:
                return (
                    "VERDICT: conflict\n"
                    "CONFIDENCE: 0.68\n"
                    "REVIEWER_NOTES: Conflicting values detected across documents.\n"
                    "FINAL_ANSWER:\n"
                    "The retrieved documents contain conflicting information. "
                    "The most recently issued circular supersedes the older handbook provision. "
                    "Please verify with the Academic Office."
                )
            # For unanswerable/generic queries escalate
            if "not contain" in u or "cannot be answered" in u or "does not contain" in u:
                return (
                    "VERDICT: escalate\n"
                    "CONFIDENCE: 0.0\n"
                    "REVIEWER_NOTES: Draft indicates no relevant policy found.\n"
                    "FINAL_ANSWER:\n"
                    "[UNSUPPORTED] No policy document covers this question."
                )
            return (
                "VERDICT: supported\n"
                "CONFIDENCE: 0.82\n"
                "REVIEWER_NOTES: All key claims are supported by the retrieved document passages.\n"
                "FINAL_ANSWER:\n"
            )

        # ── POLICY AGENT ──────────────────────────────────────────────────────
        if is_policy_agent:
            # Extract ONLY the original student question (before the document context)
            m = re.search(r'student question:\s*(.+?)(?:\ncategory:|\nintent:)', u, re.DOTALL)
            orig = m.group(1).strip() if m else ""
            if not orig:
                orig = u[:120]

            if any(kw in orig for kw in ["attendance", "75%", "70%", "absent", "present"]):
                if any(kw in orig for kw in ["minimum", "required", "sit", "eligible", "eligib"]):
                    return (
                        "According to the CMRIT college handbook, students must maintain the required "
                        "minimum attendance in each subject to be eligible for end-semester examinations. "
                        "The handbook outlines the attendance requirements, condonation provisions for "
                        "medical and genuine cases, and the consequences of attendance shortage.\n\n"
                        "CITATIONS: [CMRIT_Handbook_2024_25.pdf]"
                    )

            if any(kw in orig for kw in ["library", "fine", "book", "overdue", "borrow", "late return"]):
                return (
                    "The CMRIT library rules specify the fine for overdue books. "
                    "A per-day fine is charged for each book returned after the due date. "
                    "Students with accumulated fines above the specified threshold will have "
                    "borrowing privileges suspended until dues are paid.\n\n"
                    "CITATIONS: [CMRIT_Handbook_2024_25.pdf]"
                )

            if any(kw in orig for kw in ["scholarship", "merit", "stipend", "fee concession", "need-based"]):
                return (
                    "The CMRIT college provides merit-based and need-based scholarships to eligible students. "
                    "Merit scholarships are awarded to students who achieve top academic performance in their "
                    "department. Government scholarships for SC/ST/OBC reserved categories are processed "
                    "separately through the official government scholarship portal. The college facilitates "
                    "documentation for government schemes. Applications are accepted before the deadline "
                    "announced at the start of each semester.\n\n"
                    "CITATIONS: [CMRIT_Handbook_2024_25.pdf]"
                )

            if any(kw in orig for kw in ["exam", "supplementary", "fail", "revaluation", "backlog", "hall ticket"]):
                return (
                    "According to CMRIT examination regulations and VTU norms, students who do not pass "
                    "in their semester examinations may apply for supplementary (backlog) examinations. "
                    "Hall tickets are issued to eligible students who have cleared dues and met attendance "
                    "requirements. Revaluation of answer scripts can be requested within the prescribed "
                    "period by paying the applicable fee.\n\n"
                    "CITATIONS: [CMRIT_Handbook_2024_25.pdf]"
                )

            if any(kw in orig for kw in ["duplicate", "identity card", "id card", "id-card"]):
                return (
                    "The available CMRIT policy documents do not contain specific information about "
                    "the procedure for obtaining a duplicate identity card. This falls outside the "
                    "scope of the indexed policy documents.\n\n"
                    "CITATIONS: []"
                )

            return (
                "Based on the retrieved policy documents from the CMRIT handbook, the relevant "
                "information for your query is available in the official documentation. Please "
                "refer to the specific section cited for detailed guidance.\n\n"
                "CITATIONS: [CMRIT_Handbook_2024_25.pdf]"
            )

        # ── QUERY AGENT ───────────────────────────────────────────────────────
        if is_query_agent:
            # Extract just the student question from "Student question: ..."
            m = re.search(r'student question:\s*(.+?)$', u, re.DOTALL | re.IGNORECASE)
            q = m.group(1).strip().lower() if m else u.strip().lower()

            if any(kw in q for kw in ["attendance", "75%", "70%", "absent", "present", "condon"]):
                return ('{"category":"Attendance",'
                        '"intent":"Check attendance requirements and eligibility for examinations",'
                        '"entities":{"examination_type":"Semester Examination"},'
                        '"clarification_required":false,"clarification_question":null,'
                        '"normalized_query":"minimum attendance requirement semester examination eligibility condonation"}')

            if any(kw in q for kw in ["library", "book", "fine", "overdue", "borrow", "renew"]):
                return ('{"category":"Library",'
                        '"intent":"Check library borrowing rules and fine for overdue books",'
                        '"entities":{},'
                        '"clarification_required":false,"clarification_question":null,'
                        '"normalized_query":"library fine overdue book late return borrowing rules"}')

            if any(kw in q for kw in ["scholarship", "merit", "stipend", "fee concession", "need-based", "sc/st", "obc"]):
                return ('{"category":"Scholarships",'
                        '"intent":"Check merit scholarship eligibility and application process",'
                        '"entities":{},'
                        '"clarification_required":false,"clarification_question":null,'
                        '"normalized_query":"merit scholarship amount eligibility criteria application deadline"}')

            if any(kw in q for kw in ["exam", "examination", "supplementary", "fail", "hall ticket",
                                       "revaluation", "backlog", "grace mark", "malpractice"]):
                return ('{"category":"Examinations",'
                        '"intent":"Check examination rules eligibility and procedures",'
                        '"entities":{},'
                        '"clarification_required":false,"clarification_question":null,'
                        '"normalized_query":"examination eligibility supplementary backlog hall ticket rules"}')

            # General / unknown
            normalized = " ".join(w for w in re.findall(r'\b[a-z]{3,}\b', q)
                                   if w not in {"what","the","for","can","does","will","how","when",
                                                "where","who","do","a","an","my","me","i","if","it",
                                                "in","of","to","and","or","want","need","know","about"})
            return (f'{{"category":"General",'
                    f'"intent":"General administrative enquiry",'
                    f'"entities":{{}},'
                    f'"clarification_required":false,"clarification_question":null,'
                    f'"normalized_query":"{normalized[:100]}"}}')

        return "Demo mode: unable to identify agent type from prompt."


# ─── Provider factory ─────────────────────────────────────────────────────────

def get_llm(temperature: float = 0.1) -> BaseChatModel:
    provider = LLM_PROVIDER

    if provider == "openai" and OPENAI_API_KEY:
        from langchain_openai import ChatOpenAI
        logger.info("Using OpenAI: %s", OPENAI_MODEL)
        return ChatOpenAI(
            model=OPENAI_MODEL,
            api_key=OPENAI_API_KEY,
            temperature=temperature,
        )

    if provider == "google" and GOOGLE_API_KEY:
        from langchain_google_genai import ChatGoogleGenerativeAI
        logger.info("Using Google Gemini: %s", GOOGLE_MODEL)
        return ChatGoogleGenerativeAI(
            model=GOOGLE_MODEL,
            google_api_key=GOOGLE_API_KEY,
            temperature=temperature,
        )

    if provider == "groq" and GROQ_API_KEY:
        from langchain_groq import ChatGroq
        logger.info("Using Groq: %s", GROQ_MODEL)
        return ChatGroq(
            model=GROQ_MODEL,
            api_key=GROQ_API_KEY,
            temperature=temperature,
        )

    if provider == "ollama":
        try:
            from langchain_community.chat_models import ChatOllama
            logger.info("Using Ollama: %s", OLLAMA_MODEL)
            return ChatOllama(base_url=OLLAMA_BASE_URL, model=OLLAMA_MODEL, temperature=temperature)
        except Exception as e:
            logger.warning("Ollama unavailable (%s), falling back to demo.", e)

    logger.info("Using DemoLLM (offline mode).")
    return DemoLLM()
