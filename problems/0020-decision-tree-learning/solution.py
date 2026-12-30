import math
from collections import Counter
import numpy as np

def calculate_entropy(labels: list) -> float:
    """Calculate the entropy of a list of labels."""
    # Your code here
    dict = {}
    total = len(labels)

    for i in labels:
        dict[i] = dict.get(i, 0) + 1
    
    entropy = 0.0
    for key, items in dict.items():
        p = items/total
        entropy += -p * np.log10(p)

    return entropy

def calculate_information_gain(examples: list[dict], attr: str, target_attr: str) -> float:
    """Calculate the information gain of splitting on attr."""
    # Your code here
    
    # total entropy
    total_labels = [example[target_attr] for example in examples]
    total_entropy = calculate_entropy(total_labels)

    total = len(examples)
    weighted_entropy = 0.0

    group = {}
    for example in examples:
        value = example[attr]

        if value not in  group:
            group[value] = []
        
        group[value].append(example[target_attr])

    # Calculate weighted entropy after splitting
    for value, labels in group.items():
        prob = len(labels) / total
        weighted_entropy +=prob * calculate_entropy(labels)
    
    # Information Gain
    return total_entropy - weighted_entropy


def majority_class(examples: list[dict], target_attr: str) -> str:
    """Return the majority class. Break ties alphabetically."""
    # Your code here
    counts = {}

    for example in examples:
        label = example[target_attr]
        counts[label] = counts.get(label, 0) + 1

    max_count = max(counts.values())

    # Get classes having maximum frequency
    majority = [label for label, count in counts.items() if count == max_count]

    # Break ties alphabetically
    return sorted(majority)[0]

def learn_decision_tree(examples: list[dict], attributes: list[str], target_attr: str) -> dict:
    """Build a decision tree using the ID3 algorithm."""
    # Your code here
    
    # example 1: all ex. belong to same class
    labels = [example[target_attr] for example in examples]
    if len(set(labels)) == 1:
        return labels[0]

    # Case 2: No attributes left
    if not attributes:
        return majority_class(examples, target_attr)

    # find the maximum information gain 
    best_attr = max(
        attributes,
        key = lambda attr: calculate_information_gain(examples, attr, target_attr)
    )

    # create decision tree
    tree = {best_attr:{}}

    # Remove selected attribute
    remaining_attribute = [
        attr for attr in attributes if attr != best_attr
    ]

    # split example based on the best attributes
    values = set(example[best_attr] for example in examples)

    for value in values:
        subset = [
            example for example in examples
            if example[best_attr] == value
        ]

        subtree = learn_decision_tree(
            subset,
            remaining_attribute,
            target_attr
        )
    
        tree[best_attr][value] = subtree
    
    return tree



