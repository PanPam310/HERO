import regex
import string
import unicodedata
import numpy as np
from collections import Counter
from nltk.stem import PorterStemmer

# Initialize PorterStemmer
ps = PorterStemmer()

def _normalize(text):
    return unicodedata.normalize('NFD', text)

def normalize_answer(s):
    s = s.replace(',', "")
    def remove_articles(text):
        return regex.sub(r'\b(a|an|the|and)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))

def f1_score(prediction, ground_truth):
    prediction_tokens = [ps.stem(w) for w in normalize_answer(prediction).split()]
    ground_truth_tokens = [ps.stem(w) for w in normalize_answer(ground_truth).split()]
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    if precision + recall == 0:
        return 0
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def f1(prediction, ground_truth):
    predictions = [p.strip() for p in prediction.split(',')]
    ground_truths = [g.strip() for g in ground_truth.split(',')]
    return np.mean([max([f1_score(p, gt) for p in predictions]) for gt in ground_truths])

def calculate_bleu1_score(prediction, ground_truth):
    if not prediction or not ground_truth:
        return 0.0
        
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    
    if not pred_tokens or not gold_tokens:
        return 0.0
        
    pred_counter = Counter(pred_tokens)
    gold_counter = Counter(gold_tokens)
    
    overlap = sum((pred_counter & gold_counter).values())
    precision = overlap / len(pred_tokens)
    
    # Brevity Penalty
    c = len(pred_tokens)
    r = len(gold_tokens)
    import math
    bp = math.exp(1 - r / c) if c < r else 1.0
    
    return bp * precision

def calculate_locomo_f1(prediction, gold_answer, category):
    """
    Computes F1 score using LoCoMo-specific logic based on category.
    """
    if category == 3:
        gold_answer = gold_answer.split(';')[0].strip()
    
    # single-hop, temporal, open-domain eval without splitting for sub-answers 
    if category in [2, 3, 4]:
        return f1_score(prediction, gold_answer)
    
    # multi-hop eval by splitting entire phrase into sub-answers and computing partial F1 for each
    elif category in [1]:
        return f1(prediction, gold_answer)

    # adversarial eval --> check for selection of correct option
    elif category in [5]:
        if 'no information available' in prediction.lower() or 'not mentioned' in prediction.lower():
            return 1.0
        else:
            return 0.0
    else:
        return f1_score(prediction, gold_answer)

def eval_question_answering(qas, eval_key='pred_answer'):
    """
    Evaluates QA results using official LoCoMo logic.
    
    Args:
        qas: List of dicts containing 'pred_answer', 'gold_answer' (or 'answer'), 'category' (or 'question_type'), 'evidence'.
        eval_key: Key for the predicted answer in the dict.
        
    Returns:
        all_ems: List of F1/Accuracy scores per sample.
        all_recall: List of Recall scores per sample.
    """
    all_ems = []
    all_recall = []

    for i, line in enumerate(qas):
        # Handle answer key variations
        if 'answer' in line:
            answer = str(line['answer'])
        elif 'gold_answer' in line:
            answer = str(line['gold_answer'])
        else:
            print(f"Warning: Missing answer key in evaluation line: {line}")
            continue
            
        # Handle category/question_type
        # Official code uses 'category'. We support 'question_type' as alias.
        category = line.get('category', line.get('question_type'))
        if category is None:
             # Default to simple evaluation if type is unknown, or raise error?
             # Let's assume type 2/3/4 behavior (single-hop) as default or warn.
             # Given user dataset, we expect valid types.
             print(f"Warning: Missing category/question_type for sample, defaulting to type 2 behavior.")
             category = 2

        if category == 3:
            answer = answer.split(';')[0].strip()
        
        output = str(line.get(eval_key, ""))
        
        # single-hop, temporal, open-domain eval without splitting for sub-answers 
        if category in [2, 3, 4]:
            all_ems.append(f1_score(output, answer))
        
        # multi-hop eval by splitting entire phrase into sub-answers and computing partial F1 for each
        elif category in [1]:
            all_ems.append(f1(output, answer))

        # adversarial eval --> check for selection of correct option
        elif category in [5]:
            if 'no information available' in output.lower() or 'not mentioned' in output.lower():
                all_ems.append(1)
            else:
                all_ems.append(0)
        else:
            # Fallback for unknown categories
            all_ems.append(f1_score(output, answer))


        
        evidence = line.get('evidence', [])        
        retrieved_context = line.get('sorted_trace', [])

        retrieved_ids = line.get('retrieved_ids', [])
        
        if evidence and len(evidence) > 0:
             if retrieved_ids:
                 recall_acc = float(sum([ev in retrieved_ids for ev in evidence]))/len(evidence)
                 all_recall.append(recall_acc)
             else:
                 # No retrieved IDs available to check
                 all_recall.append(0.0) # Conservative
        else:
             all_recall.append(1.0) # No evidence needed

    return all_ems, all_recall


def analyze_aggregated_metrics(qa_results, metric_keys=['f1_score', 'bleu1_score', 'llm_accuracy']):
    """
    Computes aggregated metrics broken down by question category.
    
    Args:
        qa_results: List of dicts containing 'category' (or 'question_type'), and the scores.
        metric_keys: List of keys to aggregate.
        
    Returns:
        dict: Aggregated stats.
    """
    from collections import defaultdict
    
    total_counts = defaultdict(int)
    sum_metrics = defaultdict(lambda: defaultdict(float))
    
    # Category Descriptions
    CATEGORY_MAP = {
        1: "Multi-hop",
        2: "Temporal",
        3: "Open-domain",
        4: "Single-hop",
        5: "Adversarial"
    }
    
    for qa in qa_results:
        category = qa.get('category', qa.get('question_type', 0))
        total_counts[category] += 1
        
        for key in metric_keys:
            if key in qa:
                sum_metrics[category][key] += qa[key]

    stats = {
        'total_counts': dict(total_counts),
        'overall': {},
        'by_category': {}
    }
    
    total_samples = len(qa_results)
    overall_sums = defaultdict(float)
    
    # Process each category (cat can be int for LoCoMo or str for personamem etc.)
    for cat in total_counts:
        count = total_counts[cat]
        cat_name = CATEGORY_MAP.get(cat, str(cat))
        stats['by_category'][cat_name] = {'count': count}
        
        for key in metric_keys:
            avg = round(sum_metrics[cat][key] / count, 4) if count > 0 else 0.0
            stats['by_category'][cat_name][key] = avg
            overall_sums[key] += sum_metrics[cat][key]
                
    # Overall stats
    if total_samples > 0:
        for key in metric_keys:
            stats['overall'][key] = round(overall_sums[key] / total_samples, 4)
    else:
        for key in metric_keys:
            stats['overall'][key] = 0.0
    
    return stats
