import os
os.environ["RESET_ON_ATTEMPT"] = "1"
os.environ["AGENT_TAG"] = "B"
from agent import make_agent  # noqa
