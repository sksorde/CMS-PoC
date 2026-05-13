from PyPDF2 import PdfReader
from pdf2image import convert_from_path
import io
import fitz  # PyMuPDF
import requests
import tempfile
import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import base64
import json
import aiofiles
from PIL import Image
import uvicorn

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

categories: List[str] = [
        'Passport',
        'Driving License',
        'Bills or Receipts', 
        'Insurance Document',
        'Receipts',
        'Bank Statement',
        'Birth certificate',
        'Earning Statement',
        'Letter',
        'Forms',
        'Meeting Minutes',
        'Official Letter',
        'Demand Notice',
        'Chat/Message Converstation',
        'Mobile Phone Screenshot',

    ]


###### Utility Methods - STARTS
 
def remove_double_asterisks(classification):
    """Removes double asterisks from string values in a dictionary."""
    for key, value in classification.items():
        if isinstance(value, str):
            classification[key] = value.replace("**", "")
        elif isinstance(value, dict): #check for nested dictionaries.
            for nested_key, nested_value in value.items():
                if isinstance(nested_value, str):
                    value[nested_key] = nested_value.replace("**", "")
    return classification


def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')
    
def fixjson(badjson):
    s = badjson
    idx = 0
    while True:
        try:
            start = s.index( '": "', idx) + 4
            end1  = s.index( '",\n',idx)
            end2  = s.index( '"\n', idx)
            if end1 < end2:
                end = end1
            else:
                end = end2
            content = s[start:end]
            content = content.replace('"', '\\"')
            s = s[:start] + content + s[end:]
            idx = start + len(content) + 6
        except:
            return s
    
###### Utility Methods - ENDS


###### LLM  Calls - STARTS

def classify_image(image_path, categories):
    print(f":: Inside Classify Image Method:: ")
    base64_image = encode_image_to_base64(image_path)
    response = query_gemma3_with_images(base64_image)
    return response
    
## Call Gemma model to extract the data from the image    
def query_gemma3_with_images(imageData):
    try:
        print(f":: Inside query_gemma3_with_images Method:: ")
        modelName="gemma3:12b"
        prompt = "Extract all readable text and text chunks from this image and format it as structured Markdown. Look in the entire image always and try to retrieve all text!"
        response = requests.post('http://localhost:11434/api/generate',
            json={
                'model': modelName,
                'prompt': prompt,
                'images': [imageData],
                'stream': False,
                'temperature':0.01,
                'top_p':0.4,
                'top_k':50,
                "early_stopping": True,
                "max_new_tokens" : 500
            })
        response.raise_for_status()
        
        return response.json()
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=500, detail=f"Error calling Ollama API: {str(e)}")

## Call Llama model to process the text extracted by Gemma Model and categorize
def process_llm_response(responseText):
    print(f":: Inside process_llm_response Method:: ")
    modelName="gemma3:12b" 
    #modelName = "llama2:7b"
    # resultPrompt = f"""
    #                 Consider this input text: "{responseText}".
    #                 Classify the input text into one of the predefined categories provided in the categories: {', '.join(categories)}
            
    #                 Extract the following information and format it as a JSON Markdown object:

    #                 - Category: A brief categorization of the content.
    #                 - Confidence: A numerical score (0-1) representing the confidence in the categorization.
    #                 - Reasoning: A concise explanation of the reasoning behind the categorization.
    #                 - Key Information: [List 3 key pieces of information you can see in response text]
  
    #                 Ensure the output is strictly a VALID JSON object with the following structure.
                    
    #                 {{
    #                 "Category": "...",
    #                 "Confidence": "...",
    #                 "Reasoning": "...",
    #                 "KeyInformation": "...",
    #                 }}
                   
                    
    #                 """

    # resultPrompt = f""" Consider this input text: "{responseText}". Classify the input text into one of the predefined categories provided in the categories: {', '.join(categories)}

    #         Extract the following information and format it as a JSON object:

    #         - Category: A brief categorization of the content.
    #         - Confidence: A numerical score (0-1) representing the confidence in the categorization.
    #         - Reasoning: A concise explanation of the reasoning behind the categorization.
    #         - Sentiment: A concise sentiment analysis explaining the backgorund or context from the input text
    #         - Key Information: [List all key pieces of information you can extract from the input text, in the form of key-value pairs. The keys should be brief, descriptive titles for the information, and the values should be the corresponding information extracted from the text.]

    #         Ensure the output is strictly a VALID JSON object with the following structure:
            
    #         {{
    #         "Category": "...",
    #         "Confidence": "...",
    #         "Reasoning": "...",
    #         "Sentiment": "...",
    #         "KeyInformation": [
    #             {{
    #                 "Key1": "Value1",
    #                 "Key2": "Value2",
    #                 ...
    #             }}
    #         ]
    #         }}
    #     """
    
    resultPrompt = f""" If the input text "{responseText}" contains very minimal text, indicating that it is likely an extracted text from an image:

                    Classify the input as an "Image" category.

                    Extract the following information and format it as a JSON object:

                    - Category: "Image"
                    - Confidence: A numerical score (0-1) representing the confidence in the categorization.
                    - Reasoning: A concise explanation of why the input is classified as an image.
                    - Sentiment: "N/A" (since the input is an image).
                    - Key Information: Since the input is an image, this field can be left empty or marked as "N/A".

                    Ensure the output is strictly a VALID JSON object with the following structure:

                    {{
                        "Category": "Image",
                        "Confidence": "...",
                        "Reasoning": "...",
                        "Sentiment": "N/A",
                        "KeyInformation": []
                    }}

                Else, if the input text "{responseText}" contains a significant amount of text, indicating that it is likely not extracted from an image:

                    Classify the input text into one of the predefined categories provided in the categories: {', '.join(categories)}

                    Extract the following information and format it as a JSON object:

                    - Category: A brief categorization of the content.
                    - Confidence: A numerical score (0-1) representing the confidence in the categorization.
                    - Reasoning: A concise explanation of the reasoning behind the categorization.
                    - Sentiment: A concise sentiment analysis explaining the background or context from the input text.
                    - Key Information: [List all key pieces of information you can extract from the input text, in the form of key-value pairs. The keys should be brief, descriptive titles for the information, and the values should be the corresponding information extracted from the text.]

                    Ensure the output is strictly a VALID JSON object with the following structure:

                    {{
                        "Category": "...",
                        "Confidence": "...",
                        "Reasoning": "...",
                        "Sentiment": "...",
                        "KeyInformation": [
                            {{
                                "Key1": "Value1",
                                "Key2": "Value2",
                                ...
                            }}
                        ]
                        }}
                """
    

    
    finalResponse = requests.post('http://localhost:11434/api/generate',
                    json={
                        'model': modelName,
                        'prompt': resultPrompt,
                        'stream': False,
                        'temperature':0.01,
                        'top_p':0.4,
                        'top_k':50,
                        "early_stopping": True,
                        "max_new_tokens" : 500
                    })
    finalResponse.raise_for_status()
    return finalResponse.json()


        


@app.post("/classify-document/")
async def classify_document_endpoint(
    file: UploadFile = File(...),
    categories: List[str] = [
        'Passport',
        'Driving License',
        'Bills or Receipts', 
        'Insurance Document',
        'Receipts',
        'Bank Statement',
        'Birth certificate',
        'Earning Statement',
        'Letter',
        'Forms',
        'Meeting Minutes',
        'Official Letter',
        'Demand Notice',
        'Chat/Message Converstation',
        'Mobile Phone Screenshot',
    ]
):
    os.makedirs("temp", exist_ok=True)
    temp_path = f"temp/temp_{file.filename}"
    resultlist = []
    try:
        async with aiofiles.open(temp_path, 'wb') as out_file:
            content = await file.read()
            await out_file.write(content)
        
        if file.filename.lower().endswith(".pdf"):
            print(f"File Type ::: PDF ")
            #Check if the PDF contains only images
            doc = fitz.open(temp_path)
            page_num = 0;
            for page_num, page in enumerate(doc):
                    print(f"Page No:: : {page_num}")
                    pix = doc[page_num].get_pixmap() # Render page to pixel map
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples) 
                    img_buffer = io.BytesIO()
                    img.save(img_buffer, format="PNG") # Save as in-memory PNG
                    base64_image=base64.b64encode(img_buffer.getvalue()).decode('utf-8')
                    try:
                        result = query_gemma3_with_images(base64_image)
                        resultlist.append(result)
                    except requests.exceptions.RequestException as e:
                        raise HTTPException(status_code=500, detail=f"Error calling Llama API: {str(e)}")
        else: #image handling
            try:
                img = Image.open(temp_path)
                img.verify()
            except:
                raise HTTPException(status_code=400, detail="Invalid image file")
            print(f"File Type ::: IMG ")
            print(f"Call Classify Image Method ")
            result = classify_image(temp_path, categories)
            resultlist.append(result)
        
        
        pagewiseclassification={}
        print(f"Total Results:: : {len(resultlist)} ")
        classificationList = []
        pageNo=0
        for resultitem in resultlist:
            pageNo+=1
            classification = {}
            response_pair = {'response': resultitem['response']}
            print(f"Extracted Text:: : {response_pair}")
            response_text= response_pair['response'].replace(' **','-').replace('*','').replace('"- ','').replace('",','').replace('"",','')
            finalLLMResponse = process_llm_response(response_text)
            finalResponseElement = finalLLMResponse['response']
            startIndex = finalResponseElement.find('{')
            endIndex = finalResponseElement.rfind('}')+1
            
            jsonString = finalResponseElement[startIndex:endIndex]
            
            response_lines= jsonString.splitlines()
            print(response_lines)
            key_information_found = False
            key_information_data = []
            for line in response_lines:
                    print(line)
                    line= line.strip()
                    classification['PageNumber']=pageNo
                    if '"Category":' in line:
                        classification["Category"] = line.split('"Category":')[1].strip().replace("\"","").replace(",", "")
                    elif '"Confidence":' in line:
                        classification["Confidence"] = line.split('"Confidence":')[1].strip().replace(",", "").replace("\"","")
                    elif '"Reasoning":' in line:
                        classification["Reasoning"] = line.split('"Reasoning":')[1].strip().replace(",", "").replace("\"","")
                    elif '"Sentiment":' in line:
                        classification["Sentiment"] = line.split('"Sentiment":')[1].strip().replace(",", "").replace("\"","")
                    else:
                        if '"KeyInformation": [' in line:
                            key_information_found = True
                        elif key_information_found and line.startswith('"'):
                            value = line.strip().strip('"').rstrip(',')
                            key_information_data.append(value)
                        elif key_information_found and line.startswith(']'):
                            break;
                        classification["KeyInformation"] = key_information_data

                    if classification.get("Category")=="Image":
                        classification["Relevant"] = "No"
                    else:
                         classification["Relevant"] = "Yes"
                   
            classificationList.append(classification)
        
        pagewiseclassification['classifyresults']=classificationList
        pagewiseclassification['fileName']=file.filename
        
        json_object = json.dumps(pagewiseclassification, indent = 4)

        print(json_object)
        
        return pagewiseclassification 

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8001)                  

