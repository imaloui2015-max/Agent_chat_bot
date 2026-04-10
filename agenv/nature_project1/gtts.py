from gtts import gTTS
import os

text = "Hello ayman i can now talk to you do u no that"

tts = gTTS(text=text, lang="en")

tts.save("speech.mp3")

os.system("Start speech.mp3")