# ===== 1. IMPORTS =====
from dotenv import load_dotenv
load_dotenv()

from typing import TypedDict, Annotated, Sequence
from langgraph.graph import StateGraph, END
import operator
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from geopy.geocoders import Nominatim
import requests
import os

# ===== 2. STATE DEFINITION =====
class AllState(TypedDict):
    messages: Annotated[Sequence[str], operator.add]

# ===== 3. MODEL DEFINITION =====
model = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    temperature=0.4,      # certainty, 0=most_certain, 2=most_random
    max_tokens=2048,
)

# ===== 4. PROMPTS & CHAINS =====
# Chain 1: Extract city name
prompt_str = """
You are given one question and you have to extract city name from it.
Don't respond anything except the city name and don't reply anything if you can't find city name
Only reply the city name if it exists or reply 'no_response' if there is no city name in question

  Here is the question:
  {user_query}
"""
prompt = ChatPromptTemplate.from_template(prompt_str)
chain = prompt | model

# Chain 2: Generate response
response_prompt_str = """
You have given a weather information and you have to respond to user's query based on the information.
Here is the user query:
---
{user_query}
---

Here is the information:
---
{information}
---
"""
response_prompt = ChatPromptTemplate.from_template(response_prompt_str)
response_chain = response_prompt | model

# ===== 5. HELPER FUNCTIONS =====
def city_to_coordinates(city: str) -> tuple[float, float]:
    """Convert city name to latitude and longitude coordinates"""
    try:
        # Initialize geocoder (using OpenStreetMap's Nominatim service, free)
        geolocator = Nominatim(user_agent="weather_app")

        # Query location
        location = geolocator.geocode(city)

        if location:
            return (location.latitude, location.longitude)
        else:
            print(f"City not found: {city}")
            return (0.0, 0.0)
    except Exception as e:
        print(f"Geocoding error: {e}")
        return (0.0, 0.0)

def get_air_quality(city: str) -> str:
    """Query air quality status for a specific city"""
    try:
        # 1. Convert city to coordinates
        lat, lon = city_to_coordinates(city)

        if lat == 0.0 and lon == 0.0:
            return f"Unable to find location for city: {city}"

        # 2. Get Google API Key from environment variable
        api_key = os.getenv("GOOGLE_MAP_API_KEY")
        if not api_key:
            return "Error: GOOGLE_API_KEY not found"

        # 3. Prepare API request
        url = f"https://airquality.googleapis.com/v1/currentConditions:lookup?key={api_key}"

        # Request payload (corresponds to curl's -d parameter)
        payload = {
            "location": {
                "latitude": lat,
                "longitude": lon
            }
        }

        # Request headers (corresponds to curl's -H parameter)
        headers = {
            "Content-Type": "application/json"
        }

        # 4. Send POST request
        response = requests.post(url, json=payload, headers=headers)

        # 5. Check response
        if response.status_code == 200:
            data = response.json()
            # Parse air quality data
            if "indexes" in data:
                aqi_info = data["indexes"][0]  # Usually the first one is the primary AQI
                aqi_value = aqi_info.get("aqi", "N/A")
                category = aqi_info.get("category", "N/A")
                return f"{city} air quality: AQI {aqi_value} ({category})"
            else:
                return f"Air quality data for {city} is temporarily unavailable"
        else:
            return f"API error ({response.status_code}): {response.text}"

    except Exception as e:
        return f"Error occurred while querying air quality: {e}"


# ===== 6. NODE FUNCTIONS =====
def call_model(state: AllState):
    """Extract city name from user's query"""
    messages = state["messages"]
    user_query = messages[-1]
    response = chain.invoke({"user_query": user_query})
    return {"messages": [response.content]}

def aqi_tool(state: AllState):
    """Query city air quality"""
    context = state["messages"]
    city_name = context[-1]
    data = get_air_quality(city_name)
    return {"messages": [data]}

def responder(state: AllState):
    """Generate response based on air quality information"""
    messages = state["messages"]
    response = response_chain.invoke({
        "user_query": messages[0],
        "information": messages[-1]
    })
    return {"messages": [response.content]}

# ===== 7. CONDITIONAL FUNCTIONS =====
def query_classify(state: AllState):
    """Determine if the query is about air quality"""
    messages = state["messages"]
    city_name = messages[-1]
    if city_name.strip().lower() == "no_response":
        return "end"
    else:
        return "continue"

# ===== 8. GRAPH CONSTRUCTION =====
graph_builder = StateGraph(AllState)

# Add nodes
graph_builder.add_node("agent", call_model)
graph_builder.add_node("aqi", aqi_tool)
graph_builder.add_node("responder", responder)

# Add edges
graph_builder.add_conditional_edges(
    'agent',
    query_classify,
    {
        'continue': 'aqi',
        'end': END
    }
)
graph_builder.add_edge('aqi', 'responder')

# Set entry and finish points
graph_builder.set_entry_point("agent")
graph_builder.set_finish_point("responder")

# Compile
app = graph_builder.compile()

# ===== 9. EXECUTION =====
while True:
    user_input = input("user: ")
    if user_input.lower() in ["quit", "exit", "q"]:
        print("see ya!")
        break
    for event in app.stream({"messages": [user_input]}):
        for value in event.values():
            print("AI assistant:", value["messages"][-1])
