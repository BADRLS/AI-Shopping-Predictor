import csv
import sys

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

TEST_SIZE = 0.4


def main():

    # Check command-line arguments
    if len(sys.argv) != 2:
        sys.exit("Usage: python shopping.py data")

    # Load data from spreadsheet and split into train and test sets
    evidence, labels = load_data(sys.argv[1])
    X_train, X_test, y_train, y_test = train_test_split(
        evidence, labels, test_size=TEST_SIZE
    )

    # Train model and make predictions
    model = train_model(X_train, y_train)
    predictions = model.predict(X_test)
    sensitivity, specificity = evaluate(y_test, predictions)

    # Print results
    print(f"Correct: {(y_test == predictions).sum()}")
    print(f"Incorrect: {(y_test != predictions).sum()}")
    print(f"True Positive Rate: {100 * sensitivity:.2f}%")
    print(f"True Negative Rate: {100 * specificity:.2f}%")


def load_data(filename):
    """
    Load shopping data from a CSV file `filename` and convert into a list of
    evidence lists and a list of labels. Return a tuple (evidence, labels).
    """
    
    # Mapping months to integers as per specification
    # Note: Depending on the specific CSV version, June might be 'June' or 'Jun'.
    # This dictionary covers the standard CS50 dataset format.
    month_mapping = {
        'Jan': 0, 'Feb': 1, 'Mar': 2, 'Apr': 3, 'May': 4, 'June': 5,
        'Jul': 6, 'Aug': 7, 'Sep': 8, 'Oct': 9, 'Nov': 10, 'Dec': 11
    }

    evidence = []
    labels = []

    with open(filename) as f:
        reader = csv.reader(f)
        next(reader)  # Skip the header row

        for row in reader:
            # Parse the evidence for this row (columns 0-16)
            row_evidence = [
                int(row[0]),                            # Administrative (Int)
                float(row[1]),                          # Administrative_Duration (Float)
                int(row[2]),                            # Informational (Int)
                float(row[3]),                          # Informational_Duration (Float)
                int(row[4]),                            # ProductRelated (Int)
                float(row[5]),                          # ProductRelated_Duration (Float)
                float(row[6]),                          # BounceRates (Float)
                float(row[7]),                          # ExitRates (Float)
                float(row[8]),                          # PageValues (Float)
                float(row[9]),                          # SpecialDay (Float)
                month_mapping[row[10]],                 # Month (Int mapped from string)
                int(row[11]),                           # OperatingSystems (Int)
                int(row[12]),                           # Browser (Int)
                int(row[13]),                           # Region (Int)
                int(row[14]),                           # TrafficType (Int)
                1 if row[15] == "Returning_Visitor" else 0,  # VisitorType (1 if Returning, else 0)
                1 if row[16] == "TRUE" else 0           # Weekend (1 if TRUE, else 0)
            ]
            
            evidence.append(row_evidence)

            # Parse the label for this row (column 17)
            # Revenue is TRUE (1) or FALSE (0)
            labels.append(1 if row[17] == "TRUE" else 0)

    return (evidence, labels)


def train_model(evidence, labels):
    """
    Given a list of evidence lists and a list of labels, return a
    fitted k-nearest neighbor model (k=1) trained on the data.
    """
    model = KNeighborsClassifier(n_neighbors=1)
    model.fit(evidence, labels)
    return model


def evaluate(labels, predictions):
    """
    Given a list of actual labels and a list of predicted labels,
    return a tuple (sensitivity, specificity).
    """
    
    true_positives = 0
    true_negatives = 0
    total_positives = 0
    total_negatives = 0

    # Iterate through paired actual labels and predicted labels
    for actual, predicted in zip(labels, predictions):
        
        if actual == 1:
            total_positives += 1
            if predicted == 1:
                true_positives += 1
        else:
            total_negatives += 1
            if predicted == 0:
                true_negatives += 1

    # Calculate rates
    # Note: We assume total_positives and total_negatives are > 0 per spec
    sensitivity = true_positives / total_positives
    specificity = true_negatives / total_negatives

    return (sensitivity, specificity)


if __name__ == "__main__":
    main()