import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from collections import deque
import json
import os
import logging
import tempfile
import time


DEFAULT_REPLAY_MEMORY_LIMIT = 50_000
MIN_TRAIN_STEPS_FOR_INFERENCE = 100
DQN_HEALTH_FILE = 'dqn_health.json'

class DQNNetwork(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQNNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(64, 32)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(32, output_dim)
        
    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        return self.fc3(x)

class DQNAgent:
    def __init__(
        self,
        state_dim=10,
        action_dim=3,
        model_path='dqn_model.pth',
        replay_memory_limit=DEFAULT_REPLAY_MEMORY_LIMIT,
        min_train_steps=MIN_TRAIN_STEPS_FOR_INFERENCE,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.model_path = model_path
        self.health_path = os.path.join(
            os.path.dirname(os.path.abspath(model_path)), DQN_HEALTH_FILE
        )
        
        self.device = torch.device("cpu") # Tối ưu hóa chạy nền nhẹ nhàng
        
        self.policy_net = DQNNetwork(state_dim, action_dim).to(self.device)
        self.target_net = DQNNetwork(state_dim, action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=0.001)
        self.loss_fn = nn.MSELoss()
        
        self.memory = deque(maxlen=max(64, int(replay_memory_limit)))
        self.batch_size = 64
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.995
        self.train_step = 0
        self.min_train_steps = max(1, int(min_train_steps))
        
        self.load_model()
        self._persist_health()
        
    def get_action_q_values(self, state):
        """Returns Q-values cho [HOLD, BUY, SELL]"""
        try:
            state = torch.as_tensor(state, dtype=torch.float32, device=self.device).reshape(1, -1)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError("DQN state must be numeric") from exc
        if state.shape[1] != self.state_dim or not torch.isfinite(state).all():
            raise ValueError("DQN state has an invalid shape or non-finite values")
        self.policy_net.eval()
        with torch.no_grad():
            q_values = self.policy_net(state)
        self.policy_net.train()
        return q_values.cpu().numpy()[0]
        
    def remember(self, state, action, reward, next_state, done):
        try:
            state_array = np.asarray(state, dtype=np.float32).reshape(-1)
            next_state_array = np.asarray(next_state, dtype=np.float32).reshape(-1)
            action = int(action)
            reward = float(reward)
        except (TypeError, ValueError):
            return False
        if (
            state_array.size != self.state_dim
            or next_state_array.size != self.state_dim
            or not np.isfinite(state_array).all()
            or not np.isfinite(next_state_array).all()
            or not np.isfinite(reward)
            or action < 0
            or action >= self.action_dim
        ):
            return False
        self.memory.append((state_array, action, reward, next_state_array, bool(done)))
        return True

    def is_ready_for_inference(self):
        """Keep random, cold-start Q-values out of risk decisions."""
        return self.train_step >= self.min_train_steps

    def get_health(self):
        return {
            'mode': 'advisory',
            'train_step': int(self.train_step),
            'min_train_steps': int(self.min_train_steps),
            'replay_samples': len(self.memory),
            'inference_ready': self.is_ready_for_inference(),
            'updated_at': time.time(),
        }

    def _persist_health(self):
        temp_path = None
        try:
            directory = os.path.dirname(self.health_path)
            fd, temp_path = tempfile.mkstemp(
                dir=directory, prefix='.dqn-health-', suffix='.json.tmp'
            )
            with os.fdopen(fd, 'w', encoding='utf-8') as handle:
                json.dump(self.get_health(), handle, indent=2, ensure_ascii=False)
            os.replace(temp_path, self.health_path)
        except (OSError, TypeError, ValueError) as exc:
            logging.warning("Could not persist DQN health: %s", exc)
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
        
    def train(self):
        if len(self.memory) < self.batch_size:
            return 0.0
            
        batch = random.sample(self.memory, self.batch_size)
        
        states = torch.FloatTensor(np.array([x[0] for x in batch])).to(self.device)
        actions = torch.LongTensor(np.array([x[1] for x in batch])).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(np.array([x[2] for x in batch])).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(np.array([x[3] for x in batch])).to(self.device)
        dones = torch.FloatTensor(np.array([x[4] for x in batch])).unsqueeze(1).to(self.device)
        
        # Current Q
        current_q_values = self.policy_net(states).gather(1, actions)
        
        # Target Q
        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(1)[0].unsqueeze(1)
            target_q_values = rewards + (1 - dones) * self.gamma * max_next_q
            
        loss = self.loss_fn(current_q_values, target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
            
        self.train_step += 1
        if self.train_step % 10 == 0:
            self.update_target_network()
        self._persist_health()
            
        return loss.item()
        
    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.save_model()
        
    def save_model(self):
        temp_path = None
        try:
            directory = os.path.dirname(os.path.abspath(self.model_path))
            fd, temp_path = tempfile.mkstemp(dir=directory, prefix='.dqn-', suffix='.pth.tmp')
            os.close(fd)
            torch.save({
                'policy_net': self.policy_net.state_dict(),
                'epsilon': self.epsilon,
                'train_step': self.train_step,
            }, temp_path)
            os.replace(temp_path, self.model_path)
        except Exception as e:
            logging.error(f"Lỗi lưu model DQN: {e}")
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
        
    def load_model(self):
        if os.path.exists(self.model_path):
            try:
                # Sử dụng weights_only=True để an toàn
                checkpoint = torch.load(self.model_path, weights_only=True, map_location=self.device)
                self.policy_net.load_state_dict(checkpoint['policy_net'])
                self.target_net.load_state_dict(self.policy_net.state_dict())
                self.epsilon = checkpoint.get('epsilon', self.epsilon_min)
                self.train_step = max(0, int(checkpoint.get('train_step', 0)))
                logging.info(f"🧠 Đã nạp Model DQN (Deep RL) từ {self.model_path}")
            except Exception as e:
                logging.error(f"⚠️ Không thể nạp DQN Model: {e}")
