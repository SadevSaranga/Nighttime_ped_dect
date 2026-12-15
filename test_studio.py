"""Offline smoke test with deterministic detections. No Colab or weights needed."""
import json
import shutil
import tempfile
import time
from pathlib import Path
from unittest.mock import patch


def test_studio():
    path = Path(__file__).with_name("SATEF_Studio.ipynb")
    ns = {"__name__": __name__}
    for cell in json.loads(path.read_text(encoding="utf8"))["cells"]:
        if cell["id"] in ("tracking", "video", "interface"):
            exec("".join(cell["source"]), ns)
    cv2, np = ns["cv2"], ns["np"]
    process = ns["process_clip"]

    def simulate(*args):
        # Place a moving pedestrian in the first four frames only.
        def detect(frame):
            i = args[3].get("frames", 0)
            return [(np.array([100+i*4, 90, 150+i*4, 240]), .88, "YOLO")] if i < 4 else []
        process(*args, detector=detect)

    ns["process_clip"] = simulate
    with tempfile.TemporaryDirectory() as tmp:
        with patch("tempfile.mkdtemp", return_value=tmp):
            client = ns["make_app"](ns["PAGE"], "CPU").test_client()
        assert b"Choose video" in client.get("/").data
        clip = Path(tmp) / "test.mp4"
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
        assert writer.isOpened()
        for _ in range(18):
            writer.write(np.zeros((360, 640, 3), np.uint8))
        writer.release()
        for mode, width in (("single", 640), ("split", 1280), ("invalid", 0)):
            data = clip.read_bytes() if width else b"broken video"
            job = "/job/" + client.post("/begin").json["key"] + "/"
            for offset in range(0, len(data), 1024):
                assert client.post(job+f"chunk?offset={offset}", data=data[offset:offset+1024]).status_code == 200
            assert client.post(job+"chunk?offset=0", data=data).status_code == 400
            assert client.post(job+f"run?mode={mode}&size={len(data)}").status_code == 200
            for _ in range(300):
                status = client.get(job+"status").json
                if status["stage"] in ("Ready", "Error"):
                    break
                time.sleep(.1)
            if not width:
                assert status["stage"] == "Error"
                break
            assert status["stage"] == "Ready", status
            assert status["seen"] == 3 and status["virtual"] == 10, status
            assert (status["observed_boxes"], status["virtual_boxes"]) == (3, 10)
            assert round(status["coverage"], 1) == 72.2
            assert round(status["confidence"], 1) == 88
            assert 0 < status["reliability"] < status["confidence"]
            frame = client.get(job+"frame?i=4")
            assert frame.status_code == 200 and frame.data.startswith(b"\xff\xd8")
            assert client.get(job+"frame?i=18").status_code == 400
            header = "frame,x1,y1,x2,y2\n"

            def evaluate(lines):
                response = client.post(job+"evaluate", data=header+lines)
                assert response.status_code == 200, response.data
                return response.json

            # One empty frame, one observation, one virtual match, one false alarm
            # and two missed people. Unlabelled frames must never affect the scores.
            m = evaluate("0,,,,\n1,104,90,154,240\n4,112,90,162,240\n"
                         "5,,,,\n17,10,20,40,120\n17,80,20,120,140\n")
            assert (m["labelled"],m["tp"],m["fp"],m["fn"]) == (5,2,1,2)
            assert m["accuracy"] == 60 and m["recall"] == 50
            assert round(m["precision"],1) == 66.7 and round(m["f1"],1) == 57.1
            empty = evaluate("17,,,,\n")
            assert empty["accuracy"] == 100
            assert all(empty[k] is None for k in ("precision","recall","f1"))
            assert evaluate("1,104,90,154,240\n1,105,90,155,240\n")["fn"] == 1
            for invalid in ("18,,,,", "0,5,5,2,4", "1,,,,\n1,1,2,3,4", "1,1,2,641,4"):
                assert client.post(job+"evaluate",data=header+invalid).status_code == 400
            with client.get(job+"tracks.csv?save") as response:
                rows = response.data.decode().splitlines()
                assert len(rows) == 14 and "OBSERVED" in rows[1] and "VIRTUAL" in rows[-1]
                assert float(rows[-1].split(",")[8]) > float(rows[3].split(",")[8])
            with client.get(job+"result.mp4", headers={"Range": "bytes=0-31"}) as response:
                assert response.status_code == 206 and len(response.data) == 32
            with client.get(job+"result.mp4?save") as response:
                result = Path(tmp) / "download.mp4"
                result.write_bytes(response.data)
            cap = cv2.VideoCapture(str(result))
            assert int(cap.get(7)) == 18 and cap.read()[1].shape == (360, width, 3)
            cap.release()


if __name__ == "__main__":
    if not shutil.which("ffmpeg"):
        import imageio_ffmpeg
        import subprocess
        original = subprocess.Popen
        binary = imageio_ffmpeg.get_ffmpeg_exe()

        def with_ffmpeg(cmd, **options):
            return original([binary, *cmd[1:]], **options)

        with patch("subprocess.Popen", with_ffmpeg):
            test_studio()
    else:
        test_studio()
    print("Both views, CSV, playback ranges and invalid upload passed.")
