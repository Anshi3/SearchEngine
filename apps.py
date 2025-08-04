import streamlit as st
# Streamlit ek app banane ka tool hai Python mein.

from langchain_groq import ChatGroq
# ChatGroq ek AI model hai jo Groq company ka version hai. Tu isse baat kar sakti hai, question poochh sakti hai, aur vo smart answer dega.

from langchain_community.utilities import ArxivAPIWrapper,WikipediaAPIWrapper


# Yeh line do superpower tools laa rahi hai:
# ArxivAPIWrapper – tu Arxiv se research papers dhoondhne ke liye use karegi.
# WikipediaAPIWrapper – Wikipedia se kisi bhi topic pe info lane ke liye.

from langchain_community.tools import ArxivQueryRun,WikipediaQueryRun,DuckDuckGoSearchRun

# Yeh line woh tools import kar rahi hai jo actual search karenge:
# Tool	Kaam
# ArxivQueryRun	Arxiv pe paper dhoondhna
# WikipediaQueryRun	Wikipedia pe info dhoondhna
# DuckDuckGoSearchRun	DuckDuckGo (Google jaisa search engine) se info lana


from langchain.agents import initialize_agent,AgentType
# Agent ek smart banda hai jo decision leta hai:
# Tujhe Arxiv se answer chahiye ya Wikipedia se?
# Kis tool ko kab use karna chahiye?
# Yeh line bolti hai:
# “Mujhe ek smart assistant banana hai jo tools ka use khud decide kare”

from langchain.callbacks import StreamlitCallbackHandler

# Jaise ek teacher board pe likhta hai kya chal raha hai, waise hi yeh handler updates dikhata hai Streamlit app pe.

import os
#  Python ka ek built-in tool hai. Isse tu apne computer ka environment access kar sakti hai.

# Tu jab API key file mein rakhti hai (secret wali), toh os se usse read karti ha
from dotenv import load_dotenv

# load_dotenv() ka kaam hai uss file ko read karna taaki tu keys use kar paaye app mein.

## Arxiv and wikipedia Tools
arxiv_wrapper=ArxivAPIWrapper(top_k_results=1,doc_content_chars_max=200)
arxiv=ArxivQueryRun(api_wrapper=arxiv_wrapper)

api_wrapper=WikipediaAPIWrapper(top_k_results=1,doc_content_chars_max=200)
wiki=WikipediaQueryRun(api_wrapper=api_wrapper)

search=DuckDuckGoSearchRun(name="Search")

st.title("🔎 LangChain - Chat with search")
"""
In this example, we're using `StreamlitCallbackHandler` to display the thoughts and actions of an agent in an interactive Streamlit app.
Try more LangChain 🤝 Streamlit Agent examples at [github.com/langchain-ai/streamlit-agent](https://github.com/langchain-ai/streamlit-agent).
"""

## Sidebar for settings
st.sidebar.title("Settings")
api_key=st.sidebar.text_input("Enter your Groq API Key:",type="password")

if "messages" not in st.session_state:
    st.session_state["messages"]=[
        {"role":"assisstant","content":"Hi,I'm a chatbot who can search the web. How can I help you?"}
    ]
 
for msg in st.session_state.messages:
  st.chat_message(msg["role"]).write(msg['content'])



if prompt:=st.chat_input(placeholder="What is machine learning?"):
    st.session_state.messages.append({"role":"user","content":prompt})
    st.chat_message("user").write(prompt)

    llm=ChatGroq(groq_api_key=api_key,model_name="Llama3-8b-8192",streaming=True)
    tools=[search,arxiv,wiki]

    search_agent=initialize_agent(tools,llm,agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,handling_parsing_errors=True)



    with st.chat_message("assistant"):
        st_cb=StreamlitCallbackHandler(st.container(),expand_new_thoughts=False)
        response=search_agent.run(st.session_state.messages,callbacks=[st_cb])
        st.session_state.messages.append({'role':'assistant',"content":response})
        st.write(response)

#     📦 Matlab:

# Tu jab chat mein likhegi

# Tera likha hua message prompt mein store hoga

# Aur check bhi karega:

# “Kya kuch likha gaya hai?”

# Agar likha gaya — tab hi aage ka code chalega (append + display)
# User ka likha hua message chat notebook mein add karo.
# Jo user ne likha tha, use screen pe chat bubble ke form mein dikha do.


# """ 🔹agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION
# Iska simple matlab:

# “Agent ko koi training nahi chahiye,
# Sirf instructions se kaam karega.”

# Yani:

# Tu bolti hai: “Find info on dogs”

# Agent instructions padh ke react karega
# (jaise Wikipedia pe jaakar info laana, fir answer banana)

# 🧠 Is type ka agent fatafat decision leta hai, bina training ke.

# 🔹 handle_parsing_errors=True
# 👉 Agar beech mein agent kuch galat samajh jaaye ya format thoda off ho,
# toh error mat do, quietly manage karo.

# Jaise tu class mein kuch galat bol de, par teacher bole:

# “Koi baat nahi, samajh jaate hain.” 😄"""

# with st.chat_message("assistant"):
# #    Yeh line bolti hai:

# “Assistant ab baat karega – screen pe uska message dikhane ke liye bubble banalo.”

  # st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)

#   Ek callback handler banaya gaya hai.
# Yeh handler live update deta hai jab assistant kuch sochta hai ya likhta hai.

# st.container() ➤ ek blank jagah banata hai jahan output dikh sakta hai

# expand_new_thoughts=False ➤ yeh bolta hai ki assistant soch ke likhe, lekin baar-baar expand na kare (clean output aaye)
  # response = search_agent.run(st.session_state.messages, callbacks=[st_cb])
#   Ab agent se bolo:

# “Yeh lo user ke saare old messages (jo session_state mein save hain),
# ab iska jawaab do!”

# Agent tools ka use karega (Wikipedia, Arxiv etc),
# aur ek smart response banayega.

# Callback handler st_cb uska live process screen pe dikha sakta hai.
  # st.session_state.messages.append({'role': 'assistant', "content": response})

#   Matlab:

# “Assistant ka jo reply aaya abhi,
# use bhi messages ki notebook mein save karlo”

# Taaki jab tu refresh kare app — toh yeh bhi chat mein dikhe 🧾

  # st.write(response)
#   “Assistant ka reply ab screen pe dikha do”

# Jo response upar bana tha, wo ab bubble ke andar dikh raha hoga 👇


# ✅ Summary Table:
# Line	Kya karta hai?
# with st.chat_message("assistant"):	Assistant ka bubble banata hai
# StreamlitCallbackHandler(...)	Assistant ke reply ke updates ke liye handler
# search_agent.run(...)	Agent se smart reply banwata hai
# session_state.messages.append(...)	Assistant ka reply yaad rakhta hai
# st.write(response)	Reply screen pe dikhata hai