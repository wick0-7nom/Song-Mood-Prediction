import nltk

packages = [
    "punkt",
    "stopwords",
    "wordnet",
    "omw-1.4"
]

for package in packages:
    nltk.download(package)

print("===================================")
print("NLTK Download Completed Successfully")
print("===================================")
