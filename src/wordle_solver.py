#%%
import json
import requests
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import entropy



# ============================== Utils ==============================
def read_answer_list():
    '''Reads the list of the original 2315 answers, when the game was first released.
    Obtained from: https://gist.github.com/cfreshman/a03ef2cba789d8cf00c08f767e0fad7b.  
    '''
    with open('../data/answers.txt', 'r') as f_in:
        return sorted(f_in.read().split('\n'))


def read_valid_words_list():
    '''Reads the list of the current 14855 valid words. 
    This includes the answers and other valid words that can be used in the game. 
    Obtained from the game's source code: https://www.nytimes.com/games/wordle/index.html.
    '''
    with open('../data/valid_words.txt', 'r') as f_in:
        return sorted(f_in.read().split('\n'))


def download_word_freqs():
    '''Downloads word frequencies from the Google Ngrams API:
    https://books.google.com/ngrams/json.
    '''
    valid_words = read_valid_words_list()
    word_freqs = {w:0 for w in valid_words}
    chunk_size = 1000
    pbar = tqdm(range(0, len(valid_words), chunk_size), 
        desc='downloading word frequencies')
    
    for i in pbar:
        chunk = valid_words[i:i+chunk_size]
        url = 'https://books.google.com/ngrams/json'
        params= {
            'content': ','.join(chunk),
            'year_start': 2000, 
            'year_end': 2020 
        }
        response = requests.get(url=url, params=params)
        content = json.loads(response.content)
        chunk_freqs = {c['ngram']: np.mean(c['timeseries']) for c in content}
        word_freqs.update(chunk_freqs)
    
    with open('../data/word_freqs.json', 'w') as f_out:
        json.dump(word_freqs, f_out)


def read_word_probas():
    '''Calculates the probability of each word being the answer, based on 
    the word frequencies obtained from the Google Ngrams API.
    '''
    if not Path('../data/word_freqs.json').exists():
        download_word_freqs()
    
    with open('../data/word_freqs.json', 'r') as f_in:
        word_freqs = json.load(f_in)
        sorted_words = sorted(word_freqs, key=word_freqs.get)

        # The probability of a word is derived from a sigmoid function of the 
        # index of the word, when sorted according to frequency in the Google 
        # Ngrams dataset. The parameters u and s of the sigmoid function are 
        # arbitrary and may be changed. 
        u, s = 0.75*len(sorted_words), 1000  
        xs = np.arange(len(sorted_words))
        word_probas = 1/(1 + np.exp(-(xs - u)/s))
        word_probas /= np.sum(word_probas)
        return dict(zip(sorted_words, word_probas))


def get_color(answer, guess):
    ''' Computes the color code for a guess against an answer.
    The color code is a number between 0 and 3^5-1 = 242, iterpreted as a
    five digit base-3 number, where each digit represents the color of a letter:
    - 0: gray (letter not in answer)   
    - 1: yellow (letter in answer but not in the correct position) 
    - 2: green (letter in answer and in the correct position)

    For example:
    get_color('abide', 'speed') -> (00101)_3 -> 90
    get_color('erase', 'speed') -> (10110)_3 -> 37
    get_color('steal', 'speed') -> (20200)_3 -> 20
    get_color('crepe', 'speed') -> (01210)_3 -> 48

    This encoding is useful, since each color fits in a byte. 
    '''
    answer = list(answer)
    is_green = 5*[False]
    color = np.uint8(0)
    
    # Check green matches.
    for i in range(5):
        if guess[i] == answer[i]:
            answer[i], is_green[i] = None, True
            color += 2*3**i
    
    # Check yellow matches.
    for i in range(5):
        if not is_green[i] and guess[i] in answer: 
            answer[answer.index(guess[i])] = None
            color += 3**i
    
    return color 


def write_all_colors():
    '''Precomputes the colors for all valid words against each other.
    The output is a squared len(valid_words) x len(valid_words) matrix, 
    whose (i,j) entry is the color produced when the ith word is 
    the answer and the jth word is the guess.
    '''
    valid_words = read_valid_words_list()
    colors = np.empty((len(valid_words), len(valid_words)), dtype=np.uint8)
    
    for i, answer in enumerate(tqdm(valid_words, desc='writing all colors')):
        for j, guess in enumerate(valid_words):
            colors[i, j] = get_color(answer, guess)

    np.save('../data/all_colors.npy', colors)


def read_all_colors():
    '''Loads the precomputed colors for all valid words.'''
    if not Path('../data/all_colors.npy').exists():
        write_all_colors()
    return np.load('../data/all_colors.npy')



# ============================== Solvers ==============================
class WordleGame: 
    def __init__(self, answer):
        '''Initializes the game with a given answer.'''
        self.answer = answer
        self.max_tries = 10
    

    def test(self, solver):
        '''Tests the solver against the answer. 
        The solver should only implement the `make_guess` method
        '''
        guess = solver.make_guess()
        if guess == self.answer: return 1
        
        for i in range(2, self.max_tries+1):
            color = get_color(self.answer, guess)
            guess = solver.make_guess(color)
            if guess == self.answer: return i
        
        raise Exception(f'Solver failed to guess the answer {self.answer} in {self.max_tries} tries.')
    


class WordleSolverBase:
    def __init__(self, first_guess=None):
        '''Initializes the solver.'''
        self.valid_words = read_valid_words_list()
        self.valid_words_map = {w:i for i,w in enumerate(self.valid_words)}
        self.colors = read_all_colors()

        self.word_probas_0 = np.ones(len(self.valid_words)) / len(self.valid_words)
        self.word_probas = self.word_probas_0.copy()

        self.poss_words_idx = np.arange(len(self.valid_words))
        self.poss_words_entropy = []
        self.guesses = []
  
        self.first_guess = first_guess or self.get_best_guess()  
        

    def update_poss_words(self, color): 
        '''Updates the list of possible words. These are words that, given 
        the color patterns received, could be the final answer.
        '''
        poss_colors = self.colors[:, self.valid_words_map[self.guesses[-1]]]
        self.poss_words_idx = self.poss_words_idx[poss_colors[self.poss_words_idx] == color]

        word_probas = self.word_probas[self.poss_words_idx]
        self.word_probas = np.zeros_like(self.word_probas)
        self.word_probas[self.poss_words_idx] = word_probas / np.sum(word_probas)


    def get_guess_entropies(self):
        '''For each valid word, calculates the entropy of the distribution of 
        all possible color patterns that the given guess could produce. Color patterns 
        are weighted by the sum of the probabilities of their corresponding answer candidates. 
        '''
        color_freqs = np.zeros((len(self.valid_words), 3**5))
        weights = self.word_probas[self.poss_words_idx]

        for i in range(len(self.valid_words)):
            poss_colors = self.colors[self.poss_words_idx, i]
            color_freqs[i] = np.bincount(poss_colors, weights=weights, minlength=3**5)
        
        return entropy(color_freqs, axis=1)


    def get_best_guess(self): 
        '''Calculates the best guess given the current state of the game. 
        The criterion for the best guess is a combination of the expected entropy 
        of a given guess and the probability of the guess being correct. 
        '''
        guess_entropies = self.get_guess_entropies()
        guess_idx = max(
            range(len(self.valid_words)), 
            key=lambda i: (guess_entropies[i], self.word_probas[i])
        )
        return self.valid_words[guess_idx]


    def log_guess(self, guess):
        '''Logs a guess and the current entropy of the probability distribution
        of the valid words.
        '''
        self.poss_words_entropy.append(entropy(self.word_probas))
        self.guesses.append(guess)


    def make_guess(self, color=None):
        '''Makes the best guess, given the current state of the game and 
        the color obtained from the last guess. If no color is given, the 
        precomputed first guess is immediately returned.
        '''
        if color is None: 
            self.log_guess(self.first_guess)
            return self.first_guess
        
        self.update_poss_words(color)
        guess = self.get_best_guess()
        self.log_guess(guess)
        return guess
    

    def reset(self):
        '''Resets the state of the solver, so that it may be used to solve
        a different game.'''
        self.poss_words_idx = np.arange(len(self.valid_words))
        self.word_probas = self.word_probas_0.copy()
        self.poss_words_entropy = []
        self.guesses = []



class WordleSolverWithProbas(WordleSolverBase):
    def __init__(self, first_guess=None):
        '''Initializes the solver.'''
        super().__init__(first_guess)

        word_probas = read_word_probas()
        self.word_probas_0 = np.array([word_probas[w] for w in self.valid_words])
        self.word_probas = self.word_probas_0.copy()

    
    def predict_extra_score(self, entropy):
        '''Estimates the number of extra guesses required to end the game, based on the 
        current entropy of the distribution of words. The expression was obtained
        from a least squares regression of the number of extra guesses on the entropy and 
        e^(-entropy). The data employed was generated by simulations of WordleSolverBase.
        '''
        return -0.79*np.exp(-entropy) + 0.23*entropy + 1.78 


    def get_best_guess(self):
        '''Overrides parent method, incorporating the probability of valid words being
        the correct answer into the criterion for best guess. The best guess is the 
        word with the lowest expected score.
        '''
        cur_score = len(self.guesses) + 1
        cur_entropy = entropy(self.word_probas)
        guess_entropies = self.get_guess_entropies()
        guess_extra_scores = self.predict_extra_score(cur_entropy - guess_entropies)

        guess_scores = self.word_probas * cur_score \
            + (1-self.word_probas) * (cur_score + guess_extra_scores)
        guess_idx = np.argmin(guess_scores)
        return self.valid_words[guess_idx]



def game_simulations(solver, simulation_name):
    '''Runs simulations of the game with the given solver against all answers.
    Records the results found, including the score, guesses, and entropies.'''
    results = []
    answers = read_answer_list()
    score_sum = 0

    for answer in (pbar := tqdm(answers, desc='game simulations')):
        game = WordleGame(answer)
        score = game.test(solver)
        score_sum += score

        results.append([answer, score, solver.guesses, solver.poss_words_entropy])
        pbar.set_postfix({'mean_score': score_sum / len(results)})
        solver.reset()

    df_results = pd.DataFrame(
        results, columns=['answer', 'score', 'guesses', 'poss_words_entropy'])

    df_results.to_parquet(f'../data/results/{simulation_name}.parquet')


if __name__ == '__main__':
    solver = WordleSolverBase()
    game_simulations(solver, 'wordle_solver_base')

    solver = WordleSolverWithProbas()
    game_simulations(solver, 'wordle_solver_with_probas_v2')

# %%
