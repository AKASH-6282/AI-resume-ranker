from flask import Flask, render_template, request
import spacy
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

nlp = spacy.load("en_core_web_sm")

def extract_text_from_pdf(pdf_file):
    reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/rank", methods=["POST"])
def rank_resumes():
    job_description = request.form["job_description"]
    resumes = request.files.getlist("resumes")

    resume_texts = []
    filenames = []

    for file in resumes:
        text = extract_text_from_pdf(file)
        resume_texts.append(text)
        filenames.append(file.filename)

    documents = [job_description] + resume_texts
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(documents)

    cosine_scores = cosine_similarity(vectors[0:1], vectors[1:]).flatten()

    ranking = sorted(
        zip(filenames, cosine_scores),
        key=lambda x: x[1],
        reverse=True
    )

    result_html = "<h2>Resume Ranking Results</h2>"
    for file, score in ranking:
        result_html += f"<p><strong>{file}</strong> — Score: {score:.4f}</p>"

    return result_html

if __name__ == "__main__":
    app.run(debug=True)
