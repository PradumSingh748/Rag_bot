import streamlit as st
import tempfile

from rag_app import (
    create_vector_database,
    create_rag_chain
)


st.set_page_config(
    page_title="PDF Chatbot"
)

st.title("📄 Chat With Your PDF")


if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None


uploaded_file = st.file_uploader(
    "Upload PDF",
    type="pdf"
)


if uploaded_file:

    if st.button("Process Document"):

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp:

            temp.write(
                uploaded_file.getvalue()
            )

            pdf_path = temp.name


        with st.spinner(
            "Creating knowledge base..."
        ):

            retriever = create_vector_database(pdf_path)

            st.session_state.rag_chain = create_rag_chain(
                retriever
            )


        st.success(
            "Document processed successfully!"
        )


if st.session_state.rag_chain:

    question = st.chat_input(
        "Ask something about your document"
    )


    if question:

        with st.spinner("Thinking..."):

            response = st.session_state.rag_chain.invoke(
                question
            )


        st.chat_message("user").write(question)

        st.chat_message("assistant").write(
            response.content
        )