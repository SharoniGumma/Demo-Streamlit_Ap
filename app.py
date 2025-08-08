import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.title("Hello, Streamlit !")
st.write(":streamlit: This is your first streamlit app")
st.text(" Lets get started ")

#conditional logic with widgets

name = st.text_input("Enter your name:")
if st.button(":smile: Sharu"):
    st.success(f"Hello, {name}!. Student of MRECW :mortar_board:")

# Displaying Data and Charts
df = pd.DataFrame(np.random.randn(10,2), columns =['A', 'B'])
st.line_chart(df)

st.bar_chart(df)

st.scatter_chart(df)


#Medis Layout and Advanced widget
st.sidebar.title("Navigation")
st.image("https://th.bing.com/th/id/OIP.r457tWSAEvaQDboRslxFDQHaEK?w=323&h=182&c=7&r=0&o=7&dpr=1.3&pid=1.7&rm=3", caption="Nature Image")
st.video("https://youtu.be/Z5Hsl-8BU_E?si=EF2u43vybisrF6DY")


#File uploading and caching topics
"""upload_file = st.file_uploader("upload a csv", type='csv')
if upload_file:
    df = pd.read_csv(upload_file)
    st.dataframe(df)"""
 

st.sidebar.file_uploader("upload csv file")
file = st.file_uploader("upload a csv", type='csv')
if  file:
    df = pd.read_csv(file)
    st.dataframe(df)


st.title(" Text and Markdown Demo")
st.header("This is a Simple page")
st.subheader("This Simple page")
st.markdown("**BOLD**, *Italic*, 'code', [link](https://streamlit.io)")
st.code("for i ina range(5): print(i)", language="python")


#all types

st.text_input("What is your name?.:sunflower:")
st.text_area("write something...........")
st.number_input("Pick a number", min_value=0, max_value=100)
st.slider("C(hoose a range", 0,100)
st.selectbox("Select a fruit", ["APPLE","BANANA","CHERRY"])
st.multiselect("choose toppings for your pizza :pizza:", ["cheese", "tomato", "maida", "chilli"])
st.radio("Pick one", ["option A", "option B"])
st.checkbox(" :white_check_mark: I agree to the terms")


#Login page
if st.button("Click Me"):
    st.success("Button Clicked!")

if st.checkbox("Show Details"):
    st.info("Here are more details......")

option = st.radio("Choose view", ["Show Chart", "Show Table"])
if option == "Show Chart":
    st.write("Chart would appear here")
else:
    st.write("Table would appear here")


with st.form("login_form"):
    Username = st.text_input(" :id: Username")
    Password = st.text_input(" :1234: Password ", type='password')
    submitted = st.form_submit_button("Login")

if submitted:
    st.success(f"Welcome, {Username}!")


# Creating 2 columns
col1, col2 = st.columns(2)

with col1:
    st.button("Press me in Column 1")
with col2:
    st.button("Press me in Column 2")

"""audio_file =open("example.mp3", "rb")
st.audio(audio_file.read(), format="audio/mp3")"""

fig, ax = plt.subplots()
ax.plot([1, 2, 3], [1, 4, 9])
st.pyplot(fig)

import plotly.express as px

df = px.data.iris()
fig = px.scatter(df, x="sepal_width", y="sepal_length")
st.plotly_chart(fig)

