from fastapi import FastAPI, File, UploadFile
import pytesseract
from pdf2image import convert_from_bytes
from PIL import Image
import spacy
import io
import json

app = FastAPI()

nlp = spacy.load("en_core_web_sm")

# Our predefined list of skills, could be expanded or replaced with a more comprehensive list
SKILLS = ["Python", "Java", "JavaScript", "C++", "React", "Node.js", "Django",
          "Machine Learning", "Deep Learning", "SQL", "MongoDB", "AWS", "Docker"]

def extract_text_from_file(file: UploadFile) -> str:
    if file.filename.endswith(".pdf"):
        pdf_bytes = file.file.read()
        images = convert_from_bytes(pdf_bytes)
        text = ""
        for img in images:
            text += pytesseract.image_to_string(img)
        return text
    else:
        image = Image.open(io.BytesIO(file.file.read()))
        return pytesseract.image_to_string(image)

def extract_address(doc):
    addresses = []
    for ent in doc.ents:
        if ent.label_ in ["GPE", "LOC", "FAC", "ORG"]: # GPE: Countries, cities, states; LOC: Non-GPE locations, mountain ranges, bodies of water; FAC: Buildings, airports, highways, bridges, etc.; ORG: Organizations
            addresses.append(ent.text)
    return list(set(addresses))  # unique addresses

def extract_skills(text):
    found_skills = []
    for skill in SKILLS:
        if skill.lower() in text.lower():
            found_skills.append(skill)
    return list(set(found_skills))

def extract_experience(doc):
    experience = []
    for sent in doc.sents:
        if any(word in sent.text.lower() for word in ["experience", "worked", "working", "internship", "intern"]):
            experience.append(sent.text.strip())
    return experience

def extract_education(doc):
    education = []
    for ent in doc.ents:
        if ent.label_ == "EDUCATION":
            education.append(ent.text)
    return list(set(education))

@app.post("/extract_resume")
async def extract_resume(file: UploadFile = File(...)):
    text = extract_text_from_file(file)
    doc = nlp(text)
    skills = extract_skills(text)
    address = extract_address(doc)
    experience = extract_experience(doc)
    education = extract_education(doc)
    result = {
        "skills": skills,
        "address": address,
        "experience": experience,
        "education": education
    }
    return result

@app.get("/")
async def root():
    return {"message": "Welcome to the Resume Extraction API!"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)