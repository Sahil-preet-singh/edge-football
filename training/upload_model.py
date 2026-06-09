from roboflow import Roboflow
from dotenv import load_dotenv
import os

load_dotenv()

ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY")

rf = Roboflow(api_key=ROBOFLOW_API_KEY)
project = rf.workspace("juans-workspace-saevn").project("edgeml-meets-american-football")
version = project.version(11)

print("Uploading model to Roboflow...")
base_dir = os.path.dirname(os.path.dirname(__file__))
version.deploy(model_type="yolov11", model_path=os.path.join(base_dir, "models", "spielererkennung", "v3"))
print("Model uploaded successfully!")