import json
import google.generativeai as genai
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import numpy as np
from . import views as main_views
import retrieval.retrieval as rt

GEMINI_API_KEY = "AIzaSyDrycuLPAU1p2JzEie42VL_SJC1jowGYjo" 

genai.configure(api_key=GEMINI_API_KEY)

model = genai.GenerativeModel("gemini-2.5-flash")

ROOM_MAPPING = {
    'LivingRoom': 0, 'living room': 0, 'living': 0, 'lounge': 0,
    'MasterRoom': 1, 'master room': 1, 'master bedroom': 1, 'master': 1,
    'Kitchen': 2, 'kitchen': 2,
    'Bathroom': 3, 'bathroom': 3, 'bath': 3, 'restroom': 3, 'washroom': 3,
    'DiningRoom': 4, 'dining room': 4, 'dining': 4,
    'ChildRoom': 5, 'child room': 5, 'children room': 5, "kid's room": 5,
    'StudyRoom': 6, 'study room': 6, 'study': 6, 'office': 6,
    'SecondRoom': 7, 'second room': 7, 'secondary room': 7,
    'GuestRoom': 8, 'guest room': 8, 'guest': 8,
    'Balcony': 9, 'balcony': 9,
    'Entrance': 10, 'entrance': 10, 'entry': 10, 'foyer': 10,
    'Storage': 11, 'storage': 11, 'storeroom': 11, 'closet': 11,
    'Wall-in': 12, 'wall-in': 12, 'wall in': 12,
}

def extract_room_requirements(prompt):
    """Use LLM to extract room requirements from natural language"""

    system_prompt = """
You are a floorplan requirement extractor. Extract room counts from user prompts.

Return ONLY a JSON object with this format:
{
  "rooms": {
    "LivingRoom": 1,
    "MasterRoom": 2,
    "Bathroom": 1
  },
  "exact_match": false
}
"""

    try:
        response = model.generate_content(system_prompt + "\nUser prompt: " + prompt)
        response_text = response.text.strip()

        # Clean Markdown JSON
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0].strip()
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0].strip()

        return json.loads(response_text)

    except Exception as e:
        print("LLM Error:", e)
        return None


def convert_to_roomvalarr(extracted_data):
    roomvalarr = [0] * 14
    roomvalarr[0] = 1  # Living room = required

    rooms = extracted_data.get('rooms', {})
    exact = extracted_data.get('exact_match', False)

    bedroom_total = 0
    bedroom_types = ['MasterRoom', 'SecondRoom', 'GuestRoom', 'ChildRoom', 'StudyRoom']

    for name, count in rooms.items():
        if name not in ROOM_MAPPING:
            continue

        idx = ROOM_MAPPING[name]

        if name in bedroom_types:
            bedroom_total += count
            roomvalarr[idx] = (str(count) if exact else f"{count}+")
        elif idx == 0:
            roomvalarr[idx] = 1
        else:
            roomvalarr[idx] = (str(count) if exact else f"{count}+")

    if bedroom_total > 0:
        roomvalarr[13] = (str(bedroom_total) if exact else f"{bedroom_total}+")

    return roomvalarr


@csrf_exempt
def process_llm_prompt(request):
    if request.method != 'POST':
        return JsonResponse({"error": "Invalid request method"}, status=400)

    try:
        data = json.loads(request.body)
        user_prompt = data.get("prompt", "")
        test_name = data.get("testName", "")

        if not user_prompt:
            return JsonResponse({"error": "No prompt provided"}, status=400)
        if not test_name:
            return JsonResponse({"error": "No test boundary selected"}, status=400)

        extracted = extract_room_requirements(user_prompt)
        if not extracted:
            return JsonResponse({"error": "LLM failed to extract requirements"}, status=400)

        roomvalarr = convert_to_roomvalarr(extracted)

        # Build roomactarr, roomexaarr, roomnumarr
        roomactarr = [0] * 14
        roomexaarr = [0] * 14
        roomnumarr = [0] * 14

        roomactarr[0] = 1
        roomexaarr[0] = 1
        roomnumarr[0] = 1

        for i in range(14):
            val = roomvalarr[i]
            if val == 0:
                continue
            if isinstance(val, str) and val.endswith("+"):
                roomactarr[i] = 1
                roomexaarr[i] = 0
                roomnumarr[i] = int(val[:-1])
            else:
                roomactarr[i] = 1
                roomexaarr[i] = 1
                roomnumarr[i] = int(val)

        # Retrieval system
        test_index = main_views.testNameList.index(test_name.split(".")[0])
        data_test = main_views.test_data[test_index]

        test_data_topk = rt.retrieval(data_test, 1000, False)

        from .views import get_filter_func

        test_num = main_views.train_data_rNum[test_data_topk]
        filter_func = get_filter_func(roomactarr, roomexaarr, roomnumarr)
        matches = np.where(list(map(filter_func, test_num)))[0]

        topkList = [
            f"{main_views.trainNameList[int(test_data_topk[idx])]} .png"
            for idx in matches[:20]
        ]

        return JsonResponse({
            "results": topkList,
            "extracted": extracted,
            "roomvalarr": roomvalarr,
        })

    except Exception as e:
        import traceback
        print("Error in process_llm_prompt:", e)
        print(traceback.format_exc())
        return JsonResponse({"error": str(e)}, status=500)
