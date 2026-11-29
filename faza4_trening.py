import os
import argparse
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, BaseCallback
from waypoint_env import WaypointAviary

# Zadanie 4.1
parser = argparse.ArgumentParser()
parser.add_argument("kroki", type=float, nargs="?", default=3e6)
parser.add_argument("n_envs", type=int, nargs="?", default=8)
parser.add_argument("--wznow", default=None)
args = parser.parse_args()


class ZapiszBest(BaseCallback):
    def _on_step(self):
        with open("model/best.txt", "w") as f:
            f.write(str(self.parent.best_mean_reward))
        return True


if __name__ == "__main__":
    train_env = make_vec_env(WaypointAviary, n_envs=args.n_envs, seed=0, vec_env_cls=SubprocVecEnv)
    eval_env = make_vec_env(WaypointAviary, n_envs=1, seed=123)

    # Zadanie 4.2
    if args.wznow:
        model = PPO.load(args.wznow, env=train_env, device="cpu", tensorboard_log="logi/")
        print("wznawiam od", args.wznow, "kroki:", model.num_timesteps)
    else:
        model = PPO("MlpPolicy", train_env,
                    n_steps=1024,
                    batch_size=256,
                    learning_rate=3e-4,
                    gamma=0.99,
                    policy_kwargs=dict(net_arch=[128, 128]),
                    tensorboard_log="logi/",
                    device="cpu",
                    verbose=1)

    ewaluacja = EvalCallback(eval_env,
                             best_model_save_path="model/",
                             log_path="model/",
                             eval_freq=max(20_000 // args.n_envs, 1),
                             n_eval_episodes=10,
                             deterministic=True,
                             callback_on_new_best=ZapiszBest())
    if args.wznow and os.path.exists("model/best.txt"):
        ewaluacja.best_mean_reward = float(open("model/best.txt").read())
        print("dotychczasowy best:", round(ewaluacja.best_mean_reward, 1))
    checkpointy = CheckpointCallback(save_freq=max(100_000 // args.n_envs, 1),
                                     save_path="model/checkpointy/",
                                     name_prefix="ppo")

    # Zadanie 4.3
    try:
        model.learn(total_timesteps=int(args.kroki),
                    callback=[ewaluacja, checkpointy],
                    reset_num_timesteps=args.wznow is None,
                    tb_log_name="PPO_wznow" if args.wznow else "PPO")
    except KeyboardInterrupt:
        print("przerwano - zapisuje")
    os.makedirs("model", exist_ok=True)
    model.save("model/ostatni")
    print("zapisano model/ostatni.zip, kroki:", model.num_timesteps)
