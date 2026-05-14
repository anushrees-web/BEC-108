import sys
import os
import math
import numpy as np


states = {"s": 0, "E": 1, "5": 2, "I": 3, "e": 4}

id2state = {
    0: "s",
    1: "E",
    2: "5",
    3: "I",
    4: "e"
}


state_transition_prob = np.array([
    [0.0, 1.0, 0.0, 0.0, 0.0],
    [0.0, 0.9, 0.1, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 0.9, 0.1],
    [0.0, 0.0, 0.0, 0.0, 0.0]
])


emission_nuc_codes = {
    'A': 0,
    'C': 1,
    'G': 2,
    'T': 3
}


emission_probs = np.array([
    [0.00, 0.00, 0.00, 0.00],
    [0.25, 0.25, 0.25, 0.25],
    [0.05, 0.00, 0.95, 0.00],
    [0.40, 0.10, 0.10, 0.40],
    [0.00, 0.00, 0.00, 0.00]
])


query_sequence = "CTTCATGTGAAAGCAGACGTAAGTCA"


num_states = len(states)
seq_len = len(query_sequence)


viterbi_value_matrix = np.full((num_states, seq_len), -np.inf)

viterbi_trace_matrix = np.zeros((num_states, seq_len), dtype=int)


first_nuc = query_sequence[0]

for state_name, state_idx in states.items():

    trans_prob = state_transition_prob[states["s"]][state_idx]

    emit_prob = emission_probs[state_idx][emission_nuc_codes[first_nuc]]

    if trans_prob > 0 and emit_prob > 0:

        viterbi_value_matrix[state_idx][0] = (
            math.log(trans_prob) + math.log(emit_prob)
        )

    viterbi_trace_matrix[state_idx][0] = states["s"]


def calculate_prob_for_a_node(curr_state, col):

    max_prob = -np.inf
    max_state = 0

    curr_nuc = query_sequence[col]

    emit_prob = emission_probs[curr_state][emission_nuc_codes[curr_nuc]]

    if emit_prob == 0:
        return max_prob, max_state

    for prev_state in range(num_states):

        trans_prob = state_transition_prob[prev_state][curr_state]

        if trans_prob == 0:
            continue

        prev_prob = viterbi_value_matrix[prev_state][col - 1]

        if prev_prob == -np.inf:
            continue

        total_prob = (
            prev_prob
            + math.log(trans_prob)
            + math.log(emit_prob)
        )

        if total_prob > max_prob:
            max_prob = total_prob
            max_state = prev_state

    return max_prob, max_state


for col in range(1, seq_len):

    for curr_state in range(num_states):

        best_prob, best_prev_state = calculate_prob_for_a_node(
            curr_state,
            col
        )

        viterbi_value_matrix[curr_state][col] = best_prob

        viterbi_trace_matrix[curr_state][col] = best_prev_state


def traceback():

    last_col = seq_len - 1

    final_state = np.argmax(viterbi_value_matrix[:, last_col])

    path = [final_state]

    current_state = final_state

    for col in range(last_col, 0, -1):

        current_state = viterbi_trace_matrix[current_state][col]

        path.append(current_state)

    path.reverse()

    state_path = ""

    for p in path:
        state_path += id2state[p]

    return state_path


best_path = traceback()

print("Most probable hidden state path:")
print(best_path)

print("\nViterbi Value Matrix:")
print(viterbi_value_matrix)

print("\nViterbi Trace Matrix:")
print(viterbi_trace_matrix)
