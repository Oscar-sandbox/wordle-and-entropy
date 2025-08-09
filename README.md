![License](https://img.shields.io/badge/License-MIT-green.svg)
![Python version](https://img.shields.io/badge/python-3.12-blue.svg) 

# Solving Wordle with Information Theory

## 📘 What is Wordle?

[Wordle](https://www.nytimes.com/games/wordle/index.html) is a popular word puzzle game where players guess a hidden 5-letter word. After each guess, players receive feedback for each of the guessed letters:

- ⬜ Gray: Incorrect letter.
- 🟨 Yellow: Correct letter in the wrong position.
- 🟩 Green: Correct letter in the correct position.

The goal of the game is to find the correct answer in the minimum number of guesses. 

## 🧠 About the Algorithm

The algorithm is based on entropy minimization, as defined by Information Theory. Concretely, the best guess at any given point in the game is picked to minimize
the entropy of the distribution of all possible color patterns that the given guess could produce. In addition, the probability of a word being the right answer is 
modeled as a function of its frequency in the english language, and is included in the entropy calculation. For more details, a great explanation video by 3Blue1Brown can be found [here](https://www.youtube.com/watch?v=v68zYyaEmEA&t=54s). 

## 📊 Results

Two algorithms were produced: `WordleSolverBase` and `WordleSolverWithProbas`. The first one considers all words as equally likely, while the second one incorporates probabilities as sigmoid functions of word frequencies. Since the parameters of the sigmoid function may be varied, two versions of the second algorithm are discussed. 

The algorithms were tested against all 2315 possible answers from the original game. Their results, along with the mean and max scores, are shown below. The best mean score obtained was 3.57. 

<center>

| Algorithm                   | Mean Score | Max Score |
|:---------------------------:|:----------:|:---------:|
| `WordleSolverBase`          | 4.02       | 6         |
| `WordleSolverWithProbas V1` | 3.67       | 6         |
| `WordleSolverWithProbas V2` | 3.57       | 7         |

</center>
<br>

<p align="center">
<img src="assets/all_solvers_scores.png" width=100% />
</p>