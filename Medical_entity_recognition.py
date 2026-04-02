import spacy
 
# 1. Load biomedical NER model (diseases + chemicals)
nlp = spacy.load("en_ner_bc5cdr_md")
 
# 2. Example clinical note
text = """
The patient was diagnosed with hypertension and type 2 diabetes. 
Treatment started with metformin and later added insulin. 
He also reported occasional dizziness and fatigue.
"""
 
# 3. Run NER
doc = nlp(text)
 
# 4. Extract and print medical entities
print("Detected Medical Entities:\n")
for ent in doc.ents:
    print(f"{ent.text} [{ent.label_}]")