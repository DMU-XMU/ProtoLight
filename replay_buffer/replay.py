import numpy as np
from typing import Dict, List, Tuple
import random
from replay_buffer.segment_tree import MinSegmentTree, SumSegmentTree
from collections import namedtuple
Frame = namedtuple('Frame', ('obs', 'next_obs', 'act', 'rew', 'ret', 'done'))
PERFrame = namedtuple('PERFrame', ('obs', 'next_obs', 'act', 'rew', 'ret', 'done', 'weights', 'indices'))

class ReplayBuffer:
    """A simple numpy replay buffer."""

    def __init__(self, obs_dim: int, size: int, batch_size: int = 32, act_dim: int = 3, reward_dim: int = 2, buffer_id = None):
        self.obs_buf = np.zeros([size, obs_dim], dtype=np.float32)
        self.next_obs_buf = np.zeros([size, obs_dim], dtype=np.float32)
        self.acts_buf = np.zeros([size, act_dim], dtype=np.float32)
        self.rews_buf = np.zeros([size, reward_dim], dtype=np.float32)
        self.done_buf = np.zeros(size, dtype=np.float32)
        self.max_size, self.batch_size = size, batch_size
        self.ptr, self.size, = 0, 0
        self.buffer_id = buffer_id

    def store(
        self,
        obs: np.ndarray,
        act: np.ndarray, 
        rew: float, 
        next_obs: np.ndarray, 
        done: bool,
    ):
        sample_num = len(obs)
        if self.ptr + sample_num > self.max_size:
            self.obs_buf[:self.ptr + sample_num - self.max_size] = obs[-(self.ptr + sample_num - self.max_size):]
            self.next_obs_buf[:self.ptr + sample_num - self.max_size] = next_obs[-(self.ptr + sample_num - self.max_size):]
            self.acts_buf[:self.ptr + sample_num - self.max_size] = act[-(self.ptr + sample_num - self.max_size):]
            self.rews_buf[:self.ptr + sample_num - self.max_size] = rew[-(self.ptr + sample_num - self.max_size):]
            self.done_buf[:self.ptr + sample_num - self.max_size] = done[-(self.ptr + sample_num - self.max_size):]
            self.obs_buf[self.ptr:] = obs[:self.max_size - self.ptr]
            self.next_obs_buf[self.ptr:] = next_obs[:self.max_size - self.ptr]
            self.acts_buf[self.ptr:] = act[:self.max_size - self.ptr]
            self.rews_buf[self.ptr:] = rew[:self.max_size - self.ptr]
            self.done_buf[self.ptr:] = done[:self.max_size - self.ptr]
        else:
            self.obs_buf[self.ptr : self.ptr + sample_num] = obs
            self.next_obs_buf[self.ptr : self.ptr + sample_num] = next_obs
            self.acts_buf[self.ptr : self.ptr + sample_num] = act
            self.rews_buf[self.ptr : self.ptr + sample_num] = rew
            self.done_buf[self.ptr : self.ptr + sample_num] = done
        self.ptr = (self.ptr + sample_num) % self.max_size
        self.size = min(self.size + sample_num, self.max_size)

    def sample_batch(self):
        # 从self.size中随机选择self.batch_size个不重复的索引
        idxs = np.random.choice(self.size, size=self.batch_size, replace=False)
        # 返回一个Frame对象，其中包含obs、next_obs、act、rew、done和ret属性，分别对应self.obs_buf、self.next_obs_buf、self.acts_buf、self.rews_buf、self.done_buf和self.rews_buf中索引为idxs的元素
        return Frame(obs=self.obs_buf[idxs],
                    next_obs=self.next_obs_buf[idxs],
                    act=self.acts_buf[idxs],
                    rew=self.rews_buf[idxs],
                    done=self.done_buf[idxs],
                    ret=self.rews_buf[idxs])

    def __len__(self) -> int:
        return self.size
    

class PrioritizedReplayBuffer(ReplayBuffer):
    """Prioritized Replay buffer.
    
    Attributes:
        max_priority (float): max priority
        tree_ptr (int): next index of tree
        alpha (float): alpha parameter for prioritized replay buffer
        sum_tree (SumSegmentTree): sum tree for prior
        min_tree (MinSegmentTree): min tree for min prior to get max weight
        
    """
    
    def __init__(
        self, 
        obs_dim: int,
        size: int, 
        batch_size: int = 32, 
        alpha: float = 0.6,
        act_dim: int = 3,
        reward_dim: int = 2,
        buffer_id = None
    ):
        """Initialization."""
        assert alpha >= 0
        
        super(PrioritizedReplayBuffer, self).__init__(obs_dim, size, batch_size, act_dim, reward_dim, buffer_id)
        self.max_priority, self.tree_ptr = 1.0, 0
        self.alpha = alpha
        
        # capacity must be positive and a power of 2.
        tree_capacity = 1
        while tree_capacity < self.max_size:
            tree_capacity *= 2

        self.sum_tree = SumSegmentTree(tree_capacity)
        self.min_tree = MinSegmentTree(tree_capacity)
        
    def store(
        self, 
        obs: np.ndarray, 
        act: int, 
        rew: float, 
        next_obs: np.ndarray, 
        done: bool
    ):
        """Store experience and priority."""
        super().store(obs, act, rew, next_obs, done)
        sample_num = len(obs)
        for i in range(sample_num):
            self.sum_tree[self.tree_ptr] = self.max_priority ** self.alpha
            self.min_tree[self.tree_ptr] = self.max_priority ** self.alpha
            self.tree_ptr = (self.tree_ptr + 1) % self.max_size

    def sample_batch(self, beta: float = 0.4):
        """Sample a batch of experiences."""
        assert len(self) >= self.batch_size
        assert beta > 0
        
        indices = self._sample_proportional()
        
        obs = self.obs_buf[indices]
        next_obs = self.next_obs_buf[indices]
        acts = self.acts_buf[indices]
        rews = self.rews_buf[indices]
        done = self.done_buf[indices]
        weights = np.array([self._calculate_weight(i, beta) for i in indices])
        
        return PERFrame(obs=obs,
                        next_obs=next_obs,
                        act=acts,
                        rew=rews,
                        ret=rews,
                        done=done,
                        weights=weights,
                        indices=indices)     
        
        
    def update_priorities(self, indices: List[int], priorities: np.ndarray):
        """Update priorities of sampled transitions."""
        assert len(indices) == len(priorities)

        for idx, priority in zip(indices, priorities):
            assert priority > 0
            assert 0 <= idx < len(self)

            self.sum_tree[idx] = priority ** self.alpha
            self.min_tree[idx] = priority ** self.alpha

            self.max_priority = max(self.max_priority, priority)
            
    def _sample_proportional(self) -> List[int]:
        """Sample indices based on proportions."""
        indices = []
        p_total = self.sum_tree.sum(0, len(self) - 1)
        segment = p_total / self.batch_size
        
        for i in range(self.batch_size):
            a = segment * i
            b = segment * (i + 1)
            upperbound = random.uniform(a, b)
            idx = self.sum_tree.retrieve(upperbound)
            indices.append(idx)
            
        return indices
    
    def _calculate_weight(self, idx: int, beta: float):
        """Calculate the weight of the experience at idx."""
        # get max weight
        p_min = self.min_tree.min() / self.sum_tree.sum()
        max_weight = (p_min * len(self)) ** (-beta)
        
        # calculate weights
        p_sample = self.sum_tree[idx] / self.sum_tree.sum()
        weight = (p_sample * len(self)) ** (-beta)
        weight = weight / max_weight
        
        return weight