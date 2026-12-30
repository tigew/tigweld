import base64
import os

import pytest
from utils import *

# the switch TIGWELD_DEFER_IMAGES

server = ServerPreset.tinygemma3()

IMAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../mtmd/test-1.jpeg")


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinygemma3()
    server.n_slots = 1


def ask(text: str, n_images: int):
    with open(IMAGE, "rb") as f:
        url = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode("utf-8")
    res = server.make_request("POST", "/chat/completions", data={
        "temperature": 0.0,
        "top_k": 1,
        "logprobs": True,
        "messages": [{
            "role": "user",
            "content": [{"type": "text", "text": text}] + n_images*[{"type": "image_url", "image_url": {"url": url}}],
        }],
    })
    assert res.status_code == 200, res.body
    choice = res.body["choices"][0]
    return choice["message"]["content"], [t["logprob"] for t in choice["logprobs"]["content"]], res.body["usage"]["prompt_tokens"]


# an image that the server knows is not unpacked again, but the answer stays the same, also if the image has to be encoded again
def test_known_images(monkeypatch):
    global server
    answers = []
    for defer in ["0", "1"]:
        monkeypatch.setenv("TIGWELD_DEFER_IMAGES", defer)
        server.start()
        answers.append([
            ask("What is this:\n", 1),
            ask("What is this:\n", 1),  # known, the chat is in the slot
            ask("Look at this:\n", 1),  # known, but another chat
            ask("Look at these:\n", 2),
        ])
        server.stop()
    assert answers[0] == answers[1]
    assert answers[0][0] == answers[0][1]
