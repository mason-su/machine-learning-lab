# Machine Learning Lab

A personal machine-learning and deep-learning experiment repository, with an emphasis on **implementing models, running controlled experiments, and analyzing training behavior**.

## Interactive Demo

Try the handwritten digit recognition model directly in your browser.

Draw a digit with a mouse, touchscreen or stylus and inspect the model's prediction, softmax scores and processed 28×28 input. The same page also includes a Weight Explorer for the trained parameters and an Activation Explorer for the current forward-pass responses.

**[Launch the Handwritten Digit Recognition Demo](https://mason-su.github.io/machine-learning-lab/)**

## Projects

### [01 — Neural Network Foundations](01-neural-network-foundations/README.md)

Hands-on neural-network implementations, MNIST experiments, regularization and convolutional-network work. See the project README for implementation details, dependencies, historical results and attribution.

**Featured study: [7,644-run MNIST MLP hyperparameter study](01-neural-network-foundations/experiments/hyperparameters/core_study/README.md)**

A systematic study of network depth, hidden-layer width, mini-batch size and learning rate, plus controlled comparisons of width pattern, optimizer, regularization, initialization/activation and learning-rate schedule, including:

- Numerical stability and parameter interactions
- Effective learning and convergence behavior
- Final validation accuracy and learning-rate/batch-size trade-offs
- Train–validation generalization gaps and overfitting-like behavior
- Late training collapse and accuracy–training-time trade-offs
- Cross-suite comparison and selected settings ranked by accuracy, memory, learning cost and parameter count

**All reported accuracies are validation accuracies, not independent test accuracies.**

## Reproducibility and attribution

Refer to each project's README for its setup, experiment instructions, source-code provenance and third-party notices. Archived experiments and the new Core report are distinct; the Core report does not imply that its local training runner or full raw outputs are committed.

See [NOTICE.md](NOTICE.md) for repository-wide attribution information.
