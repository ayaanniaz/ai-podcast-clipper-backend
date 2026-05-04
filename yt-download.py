from pytubefix import YouTube
from pytubefix.cli import on_progress

url1 = "https://www.youtube.com/watch?v=jHYprxPU5tk"
url2 = "https://www.youtube.com/watch?v=JpA6rVW23zU"
url3 = "https://www.youtube.com/watch?v=fJ6i5L1QFY0&t=105s&pp=ygUIcG9kY2FzdCA%3D"

yt = YouTube(url3, on_progress_callback=on_progress)
print("Title:", yt.title)

ys = yt.streams.get_highest_resolution()
ys.download()
