from langchain.chains import ConversationalRetrievalChain
from langchain_community.llms import HuggingFacePipeline

def get_qa_chain(vectordb):
    pipe = pipeline(
        task="text2text-generation",
        model="google/flan-t5-small",
        max_new_tokens=256,
        temperature=0
    )

    llm = HuggingFacePipeline(pipeline=pipe)

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectordb.as_retriever(),
        return_source_documents=False
    )
    return chain
