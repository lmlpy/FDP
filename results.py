import json

from utils.results_sorted import result_of_per_iter, result_best_iter, result_best_iter_for_per_class
from Configs import Config
config = Config()

def main():
    with open(config.save_result_path, 'r', encoding='utf-8') as f:
        results = json.load(f)
        try:
            result_of_per_iter(results)
            result_best_iter(results)
        except:
            pass
        result_best_iter_for_per_class(results)

if __name__ == "__main__":
    main()