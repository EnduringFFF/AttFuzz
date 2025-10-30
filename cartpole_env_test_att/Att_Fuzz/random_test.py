import time

from stable_baselines3 import DQN
from tqdm import tqdm
from utils import setup_logger
import gymnasium_mod as gym



def main():
    env = gym.make('CartPole_mod-v1', render_mode='rgb_array')
    agent = DQN.load('/agents/cartpole_dqn_agent_2.zip', env=env, custom_objects={
        "learning_rate": 0.0,
        "lr_schedule": lambda _: 0.0,
        "clip_range": lambda _: 0.0,
        "exploration_schedule": lambda _: 0.0,
    })
    env.seed(seed=2026)
    crash_count = 0
    round_count = 0
    pbar = tqdm(total=1000)
    logger = setup_logger('random test cartpole', './logs/ramdom_test_cartpole.log')
    logger.info("######################### starting test##########################")
    start_fuzz_time = time.time()
    cur_time = time.time()
    while cur_time - start_fuzz_time < 3600*7 and round_count <= 1000:
        obs  = env.reset()
        init_state, env_state = env.get_state()
        obs = env.reset(init_state=init_state, env_state=env_state)
        episode_reward = 0
        step = 0
        for i in range(210):
            action, _ = agent.predict(obs, deterministic=True)
            obs, reward, done, trancated, info = env.step(action)
            episode_reward += reward
            step += 1
            if done:
                break
        if episode_reward < 210:
            crash_count += 1
            logger.info(f"found {crash_count} crach, init_state:{init_state}")
        round_count += 1
        pbar.update(1)
        cur_time = time.time()

if __name__ == "__main__":
    main()