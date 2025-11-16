# webrtc_publish.py (fixed OpenCVTrack)
import asyncio
import base64
import json
import sys
import cv2
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack, RTCConfiguration, RTCIceServer
from av import VideoFrame
import numpy as np

# --- Configuration ---
CAMERA1 = "/dev/video0"   # adjust for your NoIR (CSI or v4l)
CAMERA2 = "/dev/video1"   # adjust for your USB webcam
WIDTH = 640
HEIGHT = 360
FPS = 15
STUN_SERVER = "stun:stun.l.google.com:19302"  # public STUN

# --- Video track wrapper (DO NOT call super().__init__()) ---
class OpenCVTrack(VideoStreamTrack):
    def __init__(self, device, width=WIDTH, height=HEIGHT, fps=FPS):
        # don't call super().__init__() — aiortc examples omit it
        self.cap = cv2.VideoCapture(device)
        if not self.cap or not self.cap.isOpened():
            print(f"WARNING: cannot open video device {device}")
        # try set resolution & fps (may not be supported by some devices)
        try:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
        except Exception:
            pass
        self.width = width
        self.height = height
        self.fps = fps

    async def recv(self):
        pts, time_base = await self.next_timestamp()
        ret, frame = self.cap.read()
        if not ret:
            img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        else:
            # ensure we have a 3-channel BGR frame, resize to target
            try:
                img = cv2.resize(frame, (self.width, self.height))
            except Exception:
                # fallback if resize fails
                img = frame
        video_frame = VideoFrame.from_ndarray(img, format="bgr24")
        video_frame.pts = pts
        video_frame.time_base = time_base
        return video_frame

    def stop(self):
        try:
            if self.cap and self.cap.isOpened():
                self.cap.release()
        except Exception:
            pass
        # do not call super().stop() — aiortc base doesn't require it

async def run_offer():
    ice_servers = [RTCIceServer(urls=[STUN_SERVER])]
    pc = RTCPeerConnection(RTCConfiguration(iceServers=ice_servers))
    print("Creating PeerConnection with STUN:", STUN_SERVER)

    # create tracks for two cameras
    track1 = OpenCVTrack(CAMERA1)
    track2 = OpenCVTrack(CAMERA2)

    pc.addTrack(track1)  # video track 0
    pc.addTrack(track2)  # video track 1

    @pc.on("iceconnectionstatechange")
    def on_ice_state():
        print("ICE state:", pc.iceConnectionState)
        if pc.iceConnectionState == "failed":
            asyncio.ensure_future(pc.close())

    # create offer
    offer = await pc.createOffer()
    await pc.setLocalDescription(offer)

    # print offer as base64 so receiver can paste it
    text = base64.b64encode(json.dumps({
        "sdp": pc.localDescription.sdp,
        "type": pc.localDescription.type
    }).encode()).decode()
    print("\n=== COPY THIS OFFER (single line) and send to your friend ===\n")
    print(text)
    print("\n=== END OFFER ===\n")

    # wait for answer (paste from friend)
    print("Paste the remote answer (base64 single line), then press Enter:")
    answer_b64 = sys.stdin.readline().strip()
    if not answer_b64:
        print("No answer provided, exiting.")
        await pc.close()
        return

    try:
        obj = json.loads(base64.b64decode(answer_b64).decode())
        answer = RTCSessionDescription(sdp=obj["sdp"], type=obj["type"])
        await pc.setRemoteDescription(answer)
        print("Remote description set, streaming started.")
    except Exception as e:
        print("Failed to set remote description:", e)
        await pc.close()
        return

    # keep running until interrupted
    try:
        while True:
            await asyncio.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        await pc.close()
        track1.stop()
        track2.stop()

if __name__ == "__main__":
    asyncio.run(run_offer())
