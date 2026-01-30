import requests
import json
import time
import os
from colorama import Fore, Style
from config import SENTIMENT_API_KEY
print('\n')
print(f'{Fore.YELLOW}='*60)
print(f'{Fore.MAGENTA}WELCOME TO THE SENTIMENT ANALYSIS')
print(f'{Fore.YELLOW}='*60)

clear =lambda:os.system('clear')

API_URL = "https://router.huggingface.co/hf-inference/models/cardiffnlp/twitter-roberta-base-sentiment"

headers = {
    "Authorization": f"Bearer {SENTIMENT_API_KEY}",
    "Content-Type": "application/json"
}

def ask_hf(text, retries=3):
    payload = {"inputs": text}

    for attempt in range(retries):
        try:
            response = requests.post(API_URL, headers=headers, json=payload, timeout=60)

            if response.status_code == 503:
                print(f"{Fore.RED}Model loading… retrying")
                time.sleep(5)
                continue

            if response.status_code == 200:
                return response.json()

            raise RuntimeError(f"{Fore.RED}HF ERROR {response.status_code}: {response.text}")

        except requests.exceptions.Timeout:
            if attempt < retries - 1:
                print(f"{Fore.RED}Timeout… retrying")
                time.sleep(2)
            else:
                raise

def main():
    while True:
        text = input(f"\n{Fore.BLUE}Enter text to analyze sentiment (press 'exit' to quit):\n{Fore.YELLOW}")
        if text=='exit':
            print(f'{Fore.BLUE}BYE!\n{Style.RESET_ALL}This project uses Twitter Roberta base sentiment API from Hugging Face.')
            exit()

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
                print(f'{Fore.RED}ERROR')
                exit()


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
