import requests
import os
from colorama import Fore, Style
from config import SENTIMENT_API_KEY

clear =lambda:os.system('clear')
clear()
print('\n')
print(f'{Fore.YELLOW}='*67)
message=f'''{Fore.MAGENTA}{Style.BRIGHT}                  WELCOME TO SENTIMENT ANALYSIS!
    This program will identify the emotion of the inputed text.'''
print(message)
print(f'{Fore.YELLOW}='*67)


API_URL = "https://router.huggingface.co/hf-inference/models/cardiffnlp/twitter-roberta-base-sentiment"

headers = {
    "Authorization": f"Bearer {SENTIMENT_API_KEY}",
    "Content-Type": "application/json"
}

def ask_hf(text):
    payload = {"inputs": text}

    try:
        response = requests.post(API_URL, headers=headers, json=payload, timeout=60)
        if response.status_code == 200:
            return response.json()
        else:
            raise RuntimeError(f"{Fore.RED}HF ERROR {response.status_code}: {response.text}")
    except requests.exceptions.Timeout:
        print(f'{Fore.RED}TIMEOUT! Retry later!')
def main():
    while True:
        text = input(f"\n{Fore.BLUE}{Style.BRIGHT}Enter text to analyze sentiment (press 'exit' to quit):\n{Style.RESET_ALL}")
        if text=='exit':
            print(f'{Fore.BLUE}BYE!\n{Style.RESET_ALL}This project uses Twitter Roberta base sentiment API from Hugging Face.')
            break
        try:
            raw = ask_hf(text)
            preds = raw[0]  
            best = max(preds, key=lambda x: x["score"])
            if best['label']=='LABEL_0':
                word=f'{Fore.RED}Negative'
            elif best['label']=='LABEL_1':
                word=f'{Fore.YELLOW}Neutral'
            elif best['label']=='LABEL_2':
                word=f'{Fore.GREEN}Positive'
            else:
                print(f'{Fore.RED}ERROR!')
                break
            print(f"{Fore.CYAN}\nSentiment:", word)
            print(f"{Fore.CYAN}Confidence:{Fore.YELLOW}", round(best["score"] * 100, 2), "%")
            next=input(f'{Fore.MAGENTA}Please press ENTER to continue.')
            if next == '':
                clear()
            else:
                clear()
        except Exception as e:
            print(f"{Fore.RED}ERROR:", e)

if __name__ == "__main__":
    main()
