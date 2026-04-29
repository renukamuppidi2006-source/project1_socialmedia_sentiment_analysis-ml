import re
import nltk
from nltk.corpus import stopwords

# download once
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

def clean_text(text):
    # lowercase
    text = text.lower()
    
    # remove links
    text = re.sub(r"http\S+", "", text)
    
    # remove special characters
    text = re.sub(r"[^a-zA-Z]", " ", text)
    
    # remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()
    
    # remove stopwords
    words = text.split()
    words = [w for w in words if w not in stop_words]
    
    return " ".join(words)