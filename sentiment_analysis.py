# sentiment_analysis.py

from transformers import pipeline
import matplotlib.pyplot as plt

# Initialize the sentiment-analysis pipeline from Hugging Face
sentiment_analyzer = pipeline("sentiment-analysis")

def analyze_sentiment(text):
    """
    Analyzes the sentiment of the input text and returns the sentiment label and confidence score.
    :param text: The text to analyze.
    :return: Sentiment label and confidence score.
    """
    result = sentiment_analyzer(text)
    sentiment = result[0]['label']
    confidence = result[0]['score']
    
    return sentiment, confidence

def plot_sentiment(sentiment, confidence):
    """
    Visualizes sentiment analysis result as a bar chart.
    :param sentiment: The predicted sentiment (POSITIVE/NEGATIVE).
    :param confidence: The confidence score of the prediction.
    """
    labels = ['Positive', 'Negative']
    values = [confidence, 1-confidence] if sentiment == 'POSITIVE' else [1-confidence, confidence]
    
    plt.bar(labels, values, color=['green', 'red'])
    plt.title(f"Sentiment: {sentiment}")
    plt.xlabel("Sentiment")
    plt.ylabel("Confidence")
    plt.show()

# Test the function with a sample input
if __name__ == "__main__":
    # Sample input (you can replace this with any text)
    input_text = "I love this movie! It's amazing!"
    
    # Analyze sentiment
    sentiment, confidence = analyze_sentiment(input_text)
    print(f"Sentiment: {sentiment}, Confidence: {confidence:.4f}")
    
    # Plot the sentiment
    plot_sentiment(sentiment, confidence)
    
    # You can also use user input
    user_input = input("Enter a sentence for sentiment analysis: ")
    sentiment, confidence = analyze_sentiment(user_input)
    print(f"Sentiment: {sentiment}, Confidence: {confidence:.4f}")
    
    # Plot the sentiment
    plot_sentiment(sentiment, confidence)
