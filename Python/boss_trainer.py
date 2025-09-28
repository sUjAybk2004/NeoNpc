import os, json, datetime
from replay_buffer import ReplayBuffer
from dqn_agent import DQNAgent

class BossTrainer:
    def __init__(self, state_dim, action_dim, model_dir="AI_Boss"):
        self.model_dir = model_dir
        self.versions = os.path.join(model_dir,"versions")
        os.makedirs(self.versions, exist_ok=True)

        self.version_file = os.path.join(model_dir,"boss_versions.json")
        self.replay = ReplayBuffer(50000)
        self.agent = DQNAgent(state_dim, action_dim, self.replay, model_dir=self.versions)
        self.version = self._load_latest()

    def _load_latest(self):
        if not os.path.exists(self.version_file): return 0
        data = json.load(open(self.version_file))
        latest = data["latest_version"]
        self.agent.load(os.path.join(self.model_dir, data["versions"][-1]["path"]))
        return latest

    def save_version(self):
        self.version += 1
        fname = f"boss_v{self.version}.tf"
        fpath = os.path.join("versions",fname)
        self.agent.save(os.path.join(self.model_dir,fpath))
        entry = {"id":self.version,"path":fpath,"date":datetime.date.today().isoformat()}

        if os.path.exists(self.version_file):
            data = json.load(open(self.version_file))
        else:
            data={"latest_version":0,"versions":[]}
        data["versions"].append(entry)
        data["latest_version"]=self.version
        json.dump(data, open(self.version_file,"w"), indent=2)
        print("Saved boss",self.version)

    def train_on_match(self, transitions):
        for s,a,r,s2,d in transitions:
            self.agent.push(s,a,r,s2,d)
            self.agent.train_step()
        self.save_version()
