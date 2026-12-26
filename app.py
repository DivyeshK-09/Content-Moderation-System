from flask import Flask, request, jsonify
import cv2
from flask_cors import CORS
import yt_dlp
from videoClassify import VideoFrameClassification, SEQ_LEN

app = Flask(__name__)
CORS(app)


@app.route("/analyse", methods=["GET"])
def summary_api():
    try:
        url = request.args.get("url", "")
        video_id = url.split("=")[1].split("&")[0]
        data = classification(video_id, url)
        return jsonify(data)
    except Exception as e:
        print("error", str(e))
        return {"error": str(e)}, 500


def classification(video_id, original_url=""):
    try:
        video_url = f"https://www.youtube.com/watch?v={video_id}"
        ydl_opts = {
            "format": "mp4",
            "outtmpl": "%(title)s.%(ext)s",
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info_dict = ydl.extract_info(video_url, download=True)
            video_path = ydl.prepare_filename(info_dict)
        print(f"Download complete: {video_path}")

        video_capture = cv2.VideoCapture(video_path)
        fps = video_capture.get(cv2.CAP_PROP_FPS)
        total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))

        results = []
        frame_buffer = []
        frame_index = 0

        while frame_index < total_frames:
            ret, frame = video_capture.read()
            if not ret:
                break
            frame_buffer.append(frame)

            if len(frame_buffer) == SEQ_LEN:
                label, label_name = VideoFrameClassification(frame_buffer)
                results.append(
                    {
                        "label": label,
                        "label_name": label_name,
                        "start_frame": frame_index - SEQ_LEN + 1,
                        "end_frame": frame_index,
                    }
                )
                frame_buffer = []

            frame_index += 1

        video_capture.release()

        time_index = []
        for seg in results:
            if seg["label"] != 0:
                start_time = round(seg["start_frame"] / fps)
                end_time = round(seg["end_frame"] / fps)
                label_name = seg["label_name"]

                if (
                    time_index
                    and start_time - time_index[-1]["end"] <= 2
                    and time_index[-1]["label"] == label_name
                ):
                    time_index[-1]["end"] = end_time
                else:
                    time_index.append(
                        {"label": label_name, "start": start_time, "end": end_time}
                    )

        print(time_index)
        return {"result": time_index}

    except Exception as e:
        print(f"Error in classification: {str(e)}")
        return {"error": str(e)}


if __name__ == "__main__":
    app.run(debug=True)
