from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from typing import TypedDict, Literal

load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini")

# Schema
class Review(TypedDict):
    summary: str
    sentiment: Literal["Positive", "Negative", "Neutral"]

structured_output = model.with_structured_output(Review)

result = structured_output.invoke("""
The product quality is excellent, and I am really impressed
with the overall experience. The delivery was on time,
the packaging was good, and the product works exactly as expected.
However, the price could be a little lower. Overall, I am
satisfied with my purchase and would definitely recommend it to others.
""")

print(result)