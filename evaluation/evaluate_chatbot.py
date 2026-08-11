import os
import requests

from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRelevancyMetric,
)


# =========================================================
# 1. LOAD ENVIRONMENT VARIABLES
# =========================================================

CURRENT_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

ENV_PATH = os.path.join(
    CURRENT_DIR,
    "..",
    ".env"
)

load_dotenv(
    ENV_PATH
)

OPENAI_API_KEY = os.getenv(
    "OPENAI_API_KEY"
)


if OPENAI_API_KEY:

    print(
        "OpenAI API key loaded successfully "
        "for DeepEval."
    )

else:

    print(
        "OpenAI API key not found."
    )


# =========================================================
# 2. FASTAPI BACKEND URL
# =========================================================

BACKEND_URL = (
    "http://127.0.0.1:8000"
)


# =========================================================
# 3. DEEPEVAL MODEL
# =========================================================

DEEPEVAL_MODEL = (
    "gpt-4.1-mini"
)


print(
    f"DeepEval model: {DEEPEVAL_MODEL}"
)


# =========================================================
# 4. TEST QUESTIONS
# =========================================================

test_questions = [

    {
        "question":
            "How long does international shipping take?",

        "expected":
            "International shipping takes "
            "7-14 business days."
    },

    {
        "question":
            "What is the warranty for a TechNova laptop?",

        "expected":
            "TechNova laptops have a 1-year limited "
            "warranty covering hardware defects."
    },

    {
        "question":
            "Which courier handles international shipping?",

        "expected":
            "DHL handles international shipments."
    },

    {
        "question":
            "How much does international shipping cost?",

        "expected":
            "International shipping costs $25."
    },

    {
        "question":
            "What payment methods does TechNova accept?",

        "expected":
            "TechNova accepts Visa, MasterCard, Amex, "
            "PayPal, and Apple Pay."
    }

]


# =========================================================
# 5. CALL FASTAPI CHATBOT
# =========================================================

def call_chatbot(
    question,
    session_id
):

    print(
        f"\nTesting question: {question}"
    )

    response = requests.post(

        f"{BACKEND_URL}/chat",

        json={
            "session_id":
                session_id,

            "question":
                question
        },

        timeout=120
    )

    response.raise_for_status()

    return response.json()


# =========================================================
# 6. CLEAN ANSWER FOR DEEPEVAL
# =========================================================

def clean_answer_for_evaluation(
    answer
):

    if not answer:

        return ""

    clean_answer = answer.split(
        "\n\nSources:"
    )[0]

    return clean_answer.strip()


# =========================================================
# 7. CREATE DEEPEVAL TEST CASES
# =========================================================

test_cases = []


for index, test in enumerate(
    test_questions,
    start=1
):

    session_id = (
        f"deepeval_test_{index}"
    )

    try:

        chatbot_response = (
            call_chatbot(

                question=
                    test["question"],

                session_id=
                    session_id
            )
        )


        # -------------------------------------------------
        # FULL CHATBOT ANSWER
        # -------------------------------------------------

        full_answer = (
            chatbot_response.get(
                "answer",
                ""
            )
        )


        # -------------------------------------------------
        # REMOVE SOURCE NAMES FROM EVALUATION ANSWER
        # -------------------------------------------------

        actual_answer = (
            clean_answer_for_evaluation(
                full_answer
            )
        )


        # -------------------------------------------------
        # SOURCES
        # -------------------------------------------------

        sources = (
            chatbot_response.get(
                "sources",
                []
            )
        )


        # -------------------------------------------------
        # RETRIEVAL CONTEXT
        # -------------------------------------------------

        retrieval_context = (
            chatbot_response.get(
                "retrieval_context",
                []
            )
        )


        # -------------------------------------------------
        # FALLBACK
        # -------------------------------------------------

        if not retrieval_context:

            retrieval_context = [

                "No retrieval context was returned "
                "by the chatbot."

            ]


        # -------------------------------------------------
        # PRINT TEST DETAILS
        # -------------------------------------------------

        print(
            f"Actual answer: "
            f"{actual_answer}"
        )

        print(
            f"Expected answer: "
            f"{test['expected']}"
        )

        print(
            f"Sources: "
            f"{sources}"
        )

        print(
            "Retrieved context:"
        )


        for context_number, context in enumerate(
            retrieval_context,
            start=1
        ):

            print(
                f"\nContext {context_number}:"
            )

            print(
                context
            )


        # -------------------------------------------------
        # CREATE TEST CASE
        # -------------------------------------------------

        test_case = LLMTestCase(

            input=
                test["question"],

            actual_output=
                actual_answer,

            expected_output=
                test["expected"],

            retrieval_context=
                retrieval_context
        )


        test_cases.append(
            test_case
        )


    except requests.exceptions.ConnectionError:

        print(
            "\nERROR:"
        )

        print(
            "Could not connect to the "
            "FastAPI backend."
        )

        print(
            "Make sure the backend is running."
        )

        print(
            "Run:"
        )

        print(
            "uvicorn backend:app --reload"
        )

        raise


    except requests.exceptions.Timeout:

        print(
            "\nERROR:"
        )

        print(
            "The chatbot took too long "
            "to respond."
        )

        raise


    except requests.exceptions.HTTPError as error:

        print(
            "\nHTTP ERROR:"
        )

        print(
            error
        )

        raise


    except Exception as error:

        print(
            "\nUNEXPECTED ERROR:"
        )

        print(
            error
        )

        raise


# =========================================================
# 8. INITIALIZE DEEPEVAL METRICS
# =========================================================

print(
    "\nInitializing DeepEval metrics..."
)


# ---------------------------------------------------------
# ANSWER RELEVANCY
# GPT-4.1-NANO
# ---------------------------------------------------------

answer_relevancy = AnswerRelevancyMetric(

    threshold=0.7,

    model=DEEPEVAL_MODEL,

    include_reason=True
)


# ---------------------------------------------------------
# FAITHFULNESS
# GPT-4.1-NANO
# ---------------------------------------------------------

faithfulness = FaithfulnessMetric(

    threshold=0.7,

    model=DEEPEVAL_MODEL,

    include_reason=True
)


# ---------------------------------------------------------
# CONTEXTUAL RELEVANCY
# GPT-4.1-NANO
# ---------------------------------------------------------

contextual_relevancy = (
    ContextualRelevancyMetric(

        threshold=0.7,

        model=DEEPEVAL_MODEL,

        include_reason=True
    )
)


print(
    "DeepEval metrics initialized successfully."
)

print(
    f"Evaluation judge model: "
    f"{DEEPEVAL_MODEL}"
)


# =========================================================
# 9. RUN EVALUATION
# =========================================================

print(
    "\nStarting DeepEval evaluation..."
)

print(
    "=" * 60
)


evaluation_result = evaluate(

    test_cases=
        test_cases,

    metrics=[
        answer_relevancy,
        faithfulness,
        contextual_relevancy
    ]
)


# =========================================================
# 10. FINISH
# =========================================================

print(
    "\n" + "=" * 60
)

print(
    "DeepEval evaluation completed."
)