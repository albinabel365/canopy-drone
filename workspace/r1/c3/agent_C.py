import os
os.environ["NO_PROGRESS"] = "1"
os.environ["AGENT_TAG"] = "C"
from agent import make_agent  # noqa
