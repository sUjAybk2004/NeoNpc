import os, numpy as np, tensorflow as tf
from tensorflow.keras import layers, models, optimizers

class DQNAgent:
    def __init__(self, state_dim, action_dim, replay, lr=1e-3, gamma=0.99,
                 epsilon_start=1.0, epsilon_end=0.1, decay=50000,
                 model_dir="versions"):

        self.state_dim, self.action_dim = state_dim, action_dim
        self.replay = replay
        self.gamma, self.lr = gamma, lr
        self.epsilon, self.eps_min, self.decay = epsilon_start, epsilon_end, decay
        self.step = 0

        self.online = self._build_model()
        self.target = self._build_model()
        self.update_target()

        self.opt = optimizers.Adam(lr)

        os.makedirs(model_dir, exist_ok=True)
        self.model_dir = model_dir

    def _build_model(self):
        m = models.Sequential([
            layers.Input((self.state_dim,)),
            layers.Dense(128, activation="relu"),
            layers.Dense(128, activation="relu"),
            layers.Dense(self.action_dim)
        ])
        return m

    def act(self, state, training=True):
        if training and np.random.rand() < self.epsilon:
            return np.random.randint(self.action_dim)
        q = self.online(np.array(state).reshape(1,-1), training=False).numpy()[0]
        return int(np.argmax(q))

    def push(self,*args): self.replay.push(*args)

    def train_step(self, batch_size=64):
        if len(self.replay) < batch_size: return 0
        s,a,r,s2,d = self.replay.sample(batch_size)
        q_next = np.max(self.target(s2),axis=1)
        target = r + (1-d)*self.gamma*q_next

        with tf.GradientTape() as t:
            q = self.online(s, training=True)
            q_a = tf.reduce_sum(q * tf.one_hot(a,self.action_dim), axis=1)
            loss = tf.reduce_mean(tf.square(target-q_a))
        g = t.gradient(loss, self.online.trainable_variables)
        self.opt.apply_gradients(zip(g, self.online.trainable_variables))

        self.step += 1
        self.epsilon = max(self.eps_min, self.epsilon - (1.0-self.eps_min)/self.decay)
        if self.step % 1000 == 0: self.update_target()
        return float(loss.numpy())

    def update_target(self): self.target.set_weights(self.online.get_weights())
    def save(self, path): self.online.save_weights(path)
    def load(self, path): self.online.load_weights(path)
