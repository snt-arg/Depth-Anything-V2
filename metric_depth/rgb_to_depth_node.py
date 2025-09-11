#!/usr/bin/env python3
import rospy
from sensor_msgs.msg import Image
from std_msgs.msg import Header
from cv_bridge import CvBridge
import numpy as np
import cv2
import torch
from depth_anything_v2.dpt import DepthAnythingV2

model_configs = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}
}
encoder = 'vits' # or 'vits', 'vitb'
dataset = 'hypersim' # 'hypersim' for indoor model, 'vkitti' for outdoor model
max_depth = 20 # 20 for indoor model, 80 for outdoor model

class RGBToDepthNode:
    def __init__(self):
        self.bridge = CvBridge()

        # Params
        rgb_topic   = rospy.get_param("~rgb_topic",   "platform/camera/rgb/image_raw")
        depth_topic = rospy.get_param("~depth_topic", "platform/camera/depth/image_raw")  # publish here

        self.depth_pub = rospy.Publisher(depth_topic, Image, queue_size=10)

        # Load model (put your checkpoint path / device here)
        device_param = rospy.get_param("~device", "auto")
        if device_param == "auto":
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device_param)
        rospy.loginfo(f"Using device: {self.device}")
        self.model = self._load_model()

        self.sub = rospy.Subscriber(rgb_topic, Image, self.cb, queue_size=1, buff_size=2**24)

        rospy.loginfo("RGB->Depth node ready. Subscribing to: %s | Publishing: %s", rgb_topic, depth_topic)

    def _load_model(self):
        if DepthAnythingV2 is None:
            rospy.logwarn("DepthAnythingV2 import failed; using dummy predictor.")
            return None
        model = DepthAnythingV2(**{**model_configs[encoder], 'max_depth': max_depth})
        model.load_state_dict(torch.load(f'/home/marco/workspaces/Depth-Anything-V2/metric_depth/checkpoints/depth_anything_v2_metric_{dataset}_{encoder}.pth', map_location=self.device))
        model.to(self.device)
        model.eval()
        return model

    @torch.no_grad()
    def _predict_depth_m(self, rgb_bgr_uint8):
        """
        Input: BGR uint8 (H,W,3) OpenCV image
        Output: depth in meters, float32 (H,W)
        """
        if self.model is None:
            # Dummy: 1 meter everywhere (for wiring tests)
            return np.ones(rgb_bgr_uint8.shape[:2], dtype=np.float32)
        # Convert BGR->RGB if the model expects RGB
        rgb = cv2.cvtColor(rgb_bgr_uint8, cv2.COLOR_BGR2RGB)
        depth_m = self.model.infer_image(rgb)  # <-- replace with actual call; must return meters as float32
        if depth_m.dtype != np.float32:
            depth_m = depth_m.astype(np.float32)
        return depth_m

    def cb(self, msg: Image):
        try:
            # Convert ROS -> OpenCV BGR
            cv_bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            rospy.logerr("cv_bridge convert failed: %s", e)
            return

        try:
            depth_m = self._predict_depth_m(cv_bgr)  # float32 meters (H,W)
        except Exception as e:
            rospy.logerr("Depth prediction failed: %s", e)
            return

        # Pack as ROS Image. Use 32FC1 in meters (common for learned depth).
        depth_msg = self.bridge.cv2_to_imgmsg(depth_m, encoding="32FC1")

        # Preserve header for time/frames
        depth_msg.header = Header(
            stamp=msg.header.stamp,
            frame_id=msg.header.frame_id  # keep same optical frame as RGB
        )

        self.depth_pub.publish(depth_msg)

if __name__ == "__main__":
    import torch  # delayed import so script can load without torch for help, etc.
    rospy.init_node("rgb_to_depth_node")
    RGBToDepthNode()
    rospy.spin()
