from gtts import gTTS
import os

text = "batatoo hooooo david nama gpa batatoooooooo"

tts = gTTS(text=text, lang="en")

tts.save("speech.mp3")

os.system("Start speech.mp3")