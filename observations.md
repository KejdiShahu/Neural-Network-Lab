# Hyperparameter Tuning Results

After running the hyperparameter grid search, the best configuration for the **DeepNN** was lr = `0.01`, batch size = `32`, and weight decay = `0.0001`, achieving a validation AUC of **0.8482**. For the **BasicNN**, the best configuration was lr = `0.001`, batch size = `16`, and no weight decay.

Batch size controls how many samples the model sees before updating its weights—smaller batches introduce noise, which can help generalization. Weight decay is an L2 penalty that prevents the model from overfitting by keeping weights small.

The **DeepNN** outperformed the **BasicNN** overall, likely because its extra layers can capture more complex patterns, and the small weight decay helped regularize the model without hurting learning too much.