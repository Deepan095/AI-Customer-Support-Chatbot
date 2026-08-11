import os
import uuid
import requests
import streamlit as st


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================
#
# This controls the browser tab title, icon,
# and overall Streamlit page layout.
#
# layout="centered" keeps the chatbot UI in the
# middle of the page.
# =========================================================

st.set_page_config(
    page_title="TechNova Support",
    page_icon="💬",
    layout="centered"
)


# =========================================================
# 2. FASTAPI BACKEND URL
# =========================================================
#
# IMPORTANT:
#
# When running normally on your Windows laptop:
#
#     frontend -> http://127.0.0.1:8000
#
# When running inside Docker:
#
#     frontend container -> http://backend:8000
#
# Docker Compose will provide the BACKEND_URL
# environment variable.
#
# If BACKEND_URL is not provided, Python uses
# http://127.0.0.1:8000 as the default.
#
# This allows the SAME frontend code to work:
#
# - locally
# - inside Docker
# - later on the VPS
# =========================================================

BACKEND_URL = os.getenv(
    "BACKEND_URL",
    "http://127.0.0.1:8000"
)


# =========================================================
# 3. SESSION INITIALIZATION
# =========================================================
#
# Streamlit reruns the complete Python file
# whenever the user interacts with the page.
#
# st.session_state allows us to keep information
# between those reruns.
#
# We store:
#
# session_id -> identifies this conversation
# messages   -> stores messages displayed in UI
# =========================================================


# ---------------------------------------------------------
# Create one unique session ID per conversation
# ---------------------------------------------------------

if "session_id" not in st.session_state:

    st.session_state.session_id = str(
        uuid.uuid4()
    )


# ---------------------------------------------------------
# Create an empty chat history when the app starts
# ---------------------------------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


# =========================================================
# 4. PAGE TITLE
# =========================================================

st.title(
    "💬 TechNova Customer Support"
)


st.caption(
    "Ask questions about shipping, returns, "
    "refunds, warranties, troubleshooting, "
    "accounts and payments."
)


# =========================================================
# 5. SIDEBAR
# =========================================================
#
# The sidebar displays:
#
# - Current session ID
# - Clear Conversation button
#
# The Clear Conversation button clears:
#
# 1. Backend memory
# 2. Frontend UI history
# 3. Creates a fresh session ID
# =========================================================

with st.sidebar:

    st.header(
        "Chat Controls"
    )


    # -----------------------------------------------------
    # Display session ID
    # -----------------------------------------------------

    st.write(
        "Session ID:"
    )

    st.code(
        st.session_state.session_id
    )


    # -----------------------------------------------------
    # Clear conversation button
    # -----------------------------------------------------

    if st.button(
        "Clear Conversation",
        use_container_width=True
    ):

        try:

            # ---------------------------------------------
            # Ask FastAPI backend to clear its memory
            # for the current session.
            # ---------------------------------------------

            response = requests.post(
                f"{BACKEND_URL}/clear-memory",

                json={
                    "session_id":
                        st.session_state.session_id
                },

                timeout=30
            )


            # ---------------------------------------------
            # Backend successfully cleared memory
            # ---------------------------------------------

            if response.status_code == 200:

                # Clear frontend messages
                st.session_state.messages = []


                # Create a completely new session ID
                st.session_state.session_id = str(
                    uuid.uuid4()
                )


                st.success(
                    "Conversation cleared."
                )


                # Rerun Streamlit so the cleared
                # conversation immediately appears.
                st.rerun()


            # ---------------------------------------------
            # Backend returned some error
            # ---------------------------------------------

            else:

                st.error(
                    "Unable to clear conversation."
                )


        # -------------------------------------------------
        # Backend is unreachable
        # -------------------------------------------------

        except requests.exceptions.ConnectionError:

            st.error(
                "Could not connect to the backend."
            )


        # -------------------------------------------------
        # Request timed out
        # -------------------------------------------------

        except requests.exceptions.Timeout:

            st.error(
                "The backend took too long to respond."
            )


        # -------------------------------------------------
        # Other request errors
        # -------------------------------------------------

        except requests.exceptions.RequestException as error:

            st.error(
                f"Request error: {error}"
            )


# =========================================================
# 6. DISPLAY EXISTING CHAT HISTORY
# =========================================================
#
# Streamlit reruns after every message.
#
# Therefore, we loop through previously saved messages
# and display them every time the app reruns.
#
# Example:
#
# messages = [
#     {
#         "role": "user",
#         "content": "How long is shipping?"
#     },
#     {
#         "role": "assistant",
#         "content": "7-14 business days."
#     }
# ]
# =========================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )


# =========================================================
# 7. CHAT INPUT
# =========================================================
#
# st.chat_input creates the text box at the
# bottom of the Streamlit chatbot.
#
# When the customer presses Enter,
# the message is returned into user_question.
# =========================================================

user_question = st.chat_input(
    "Ask a TechNova support question..."
)


# =========================================================
# 8. PROCESS USER QUESTION
# =========================================================

if user_question:


    # =====================================================
    # 8A. SAVE USER MESSAGE
    # =====================================================

    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_question
        }
    )


    # =====================================================
    # 8B. DISPLAY USER MESSAGE
    # =====================================================

    with st.chat_message(
        "user"
    ):

        st.markdown(
            user_question
        )


    # =====================================================
    # 8C. CALL FASTAPI BACKEND
    # =====================================================
    #
    # Request flow:
    #
    # Streamlit
    #     ↓
    # POST /chat
    #     ↓
    # FastAPI backend
    #     ↓
    # NeMo Guardrail
    #     ↓
    # Memory
    #     ↓
    # FAISS retrieval
    #     ↓
    # GPT reranking
    #     ↓
    # Neo4j
    #     ↓
    # GPT-4.1-nano
    #     ↓
    # Response
    #
    # =====================================================

    with st.chat_message(
        "assistant"
    ):

        with st.spinner(
            "Thinking..."
        ):

            try:

                response = requests.post(
                    f"{BACKEND_URL}/chat",

                    json={
                        "session_id":
                            st.session_state.session_id,

                        "question":
                            user_question
                    },

                    timeout=120
                )


                # =========================================
                # REQUEST SUCCESS
                # =========================================

                if response.status_code == 200:

                    data = response.json()


                    # -------------------------------------
                    # Read chatbot answer
                    # -------------------------------------

                    answer = data.get(
                        "answer",
                        (
                            "I could not generate "
                            "a response."
                        )
                    )


                    # -------------------------------------
                    # Display assistant answer
                    # -------------------------------------

                    st.markdown(
                        answer
                    )


                    # -------------------------------------
                    # Store assistant response
                    # -------------------------------------

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer
                        }
                    )


                    # =====================================
                    # SHOW GUARDRAIL INFORMATION
                    # =====================================
                    #
                    # Example:
                    #
                    # blocked_by = "input_guardrail"
                    #
                    # UI displays:
                    #
                    # Request handled by input guardrail.
                    #
                    # =====================================

                    blocked_by = data.get(
                        "blocked_by"
                    )


                    if blocked_by:

                        st.warning(
                            f"Request handled by "
                            f"{blocked_by.replace('_', ' ')}."
                        )


                # =========================================
                # BACKEND RETURNED ERROR STATUS
                # =========================================

                else:

                    error_message = (
                        "The backend returned "
                        f"status code "
                        f"{response.status_code}."
                    )

                    st.error(
                        error_message
                    )


            # =================================================
            # FASTAPI BACKEND NOT RUNNING / NOT REACHABLE
            # =================================================

            except requests.exceptions.ConnectionError:

                st.error(
                    "Could not connect to the FastAPI backend. "
                    f"Configured backend URL: {BACKEND_URL}"
                )


            # =================================================
            # REQUEST TIMEOUT
            # =================================================

            except requests.exceptions.Timeout:

                st.error(
                    "The chatbot took too long "
                    "to respond."
                )


            # =================================================
            # OTHER REQUEST ERROR
            # =================================================

            except requests.exceptions.RequestException as error:

                st.error(
                    f"Request error: {error}"
                )


            # =================================================
            # UNEXPECTED ERROR
            # =================================================

            except Exception as error:

                st.error(
                    f"Unexpected error: {error}"
                )