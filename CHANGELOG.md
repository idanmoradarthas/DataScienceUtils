# Change Log
All notable changes to this project will be documented in this file.

## [Unreleased]

### Breaking Changes

- **XAI Tree Plotting**: `ds_utils.xai.draw_tree` and `ds_utils.xai.draw_dot_data` are removed, together with the `pydotplus` dependency and the system Graphviz requirement. Use `sklearn.tree.plot_tree` to draw a decision tree with matplotlib only. For custom DOT rendering, use Graphviz or pydot directly. The direct `pyparsing` dependency (previously capped below 3.3.0 for pydotplus compatibility) is also removed.

## [1.10.0] - 2026-12-10

### Breaking Changes

- **Python Version Support**: Python 3.10 is no longer supported; the minimum version is now Python 3.11. Supported versions are 3.11, 3.12, 3.13, and 3.14.
- **Dependency Version Changes**: The minimum version of `matplotlib` is raised from 3.8.4 to 3.11.2, and `pandas` from 2.1.4 to 3.0.0. A new upper bound is set on `pyparsing` to <3.3.0 for compatibility.
- **Metrics Submodule Imports**: Five names no longer import from `ds_utils.metrics` and now raise ImportError. They moved to `ds_utils.metrics.confusion_matrix` (`plot_confusion_matrix`), `ds_utils.metrics.curves` (`plot_precision_recall_curve_with_thresholds_annotations`, `plot_roc_curve_with_thresholds_annotations`), `ds_utils.metrics.learning_curves` (`plot_metric_growth_per_labeled_instances`), and `ds_utils.metrics.probability_analysis` (`visualize_accuracy_grouped_by_probability`).
- **Preprocess Submodule Imports**: Seven names no longer import from `ds_utils.preprocess` and now raise ImportError. They moved to `ds_utils.preprocess.statistics` (`compute_mutual_information`, `extract_statistics_dataframe_per_label`, `get_correlated_features`) and `ds_utils.preprocess.visualization` (`plot_correlation_dendrogram`, `plot_features_interaction`, `visualize_correlations`, `visualize_feature`).
- **Unsupervised Submodule Imports**: Four names no longer import from `ds_utils.unsupervised` and now raise ImportError. They moved to `ds_utils.unsupervised.cluster_diagnostics` (`plot_cluster_cardinality`, `plot_cluster_magnitude`, `plot_magnitude_vs_cardinality`) and `ds_utils.unsupervised.cluster_number` (`plot_loss_vs_cluster_number`).

### Added

- **Error Analysis Tools**: Added `generate_error_analysis_report` and `plot_error_analysis_chart` to analyze prediction errors. The report groups predictions by feature values to compute error rates, while the chart visualizes errors relative to predicted probabilities for binary and multi-class classification.
- **Regression Error Curves**: Added `plot_rec_curve_with_annotations` and `regression_auc_score` to evaluate regression models. These functions plot Regression Error Characteristic curves with AUC annotations and calculate the Area Over the Curve metric.
- **Directional Time Series Metrics**: Added `directional_accuracy_score` and `directional_bias_score` to measure the accuracy and bias of directional predictions in time series data, with options to handle equal values and sample weights.
- **Cluster Diagnostics and Projections**: Added `plot_silhouette_analysis`, `plot_silhouette_score_vs_cluster_number`, `plot_clusters`, and `plot_clusters_plotly` to visualize clustering results. These functions plot silhouette coefficients, silhouette scores against cluster counts, and 2D scatter plots of clusters using PCA, t-SNE, or UMAP.
- **Pipeline Transformers**: Added `MultiLabelBinarizerTransformer` and `SentenceEmbeddingTransformer` to wrap scikit-learn and sentence-transformers models for use in pipelines. The sentence transformer supports configurable models, batch sizes, and embedding normalization.
- **PCA Variance Plot**: Added `plot_pca_explained_variance` to plot the cumulative explained variance ratio of PCA components, with options for scaling and custom PCA parameters.
- **Optional Install Extras**: Added optional install extras `data-science-utils[nlp]` for sentence-transformers and `data-science-utils[umap]` for umap-learn to support the new transformers and cluster projection features.
- **Agent Skills and Installers**: Added six new Agent Skills: `ds-utils-metrics`, `ds-utils-preprocess`, `ds-utils-strings`, `ds-utils-transformers`, `ds-utils-unsupervised`, and `ds-utils-xai`. Included installer scripts `install.ps1` and `install.sh` to set up these skills for AI coding assistants.

### Changed

- **Tag Encoding**: `append_tags_to_frame` now builds its columns with the scikit-learn multi-label binarizer and has a new `sparse` parameter, which returns a DataFrame with sparse columns. `sparse` was inserted before `tokenizer`, so calls that passed `tokenizer` by position will break; pass `tokenizer` by keyword.
- **Preprocess Plotting Parameters**: In `plot_features_interaction`, added `remove_na` to exclude rows with missing values and `show_ratios` to display ratios in categorical plots. In `visualize_feature`, datetime features are now drawn as a 2D heatmap of day of week by week instead of a line plot, and the new parameters are `first_day_of_week` to set the first day of the week, `show_counts` to display bar values, and `order` to control category ordering.
- **CI and Skills Validation**: CI now includes Tier 1 static validation (blocking) and Tier 2 similarity (blocking) checks using NVIDIA SkillEvaluator. Tier 2 dedup is advisory, judged by Ollama models IBM granite4.1:3b and Microsoft phi4-mini:3.8b. The Build workflow added a Windows job `skills-installer-windows` and now tests Python 3.14.

### Fixed

- **Precision-Recall Chance Level**: In `plot_precision_recall_curve_with_thresholds_annotations`, the parameter `add_random_classifier_line` is replaced by `plot_chance_level`, as in scikit-learn, and the new `chance_level_kw` styles the chance level line. In `plot_roc_curve_with_thresholds_annotations`, the new `random_classifier_line_kw` styles the random classifier line.
- **Missing Features in Mutual Information**: Fixed `compute_mutual_information` to handle features that contain only missing values. Previously, it raised an IndexError; now it issues a UserWarning and ignores these features, returning a score of 0.0 for them.
- **Learning Curve Label Shapes**: Fixed `plot_metric_growth_per_labeled_instances` to accept 1-D arrays, Series, DataFrames, and lists for labels, in addition to the previously supported shapes.

## [1.9.0] - 2025-10-08

### Added

- **Mutual Information Scoring**: Added `compute_mutual_information` method to preprocessing module for feature selection and analysis.
- **Enhanced Visualization**: Replaced box plots with violin plots for numeric vs categorical feature interactions in `plot_features_interaction`.
- **Development Tools**: Integrated Ruff for code linting and formatting.
- **Deployment**: Added bash conda deployment script for improved CI/CD.

### Changed

- **Build System**: Migrated from tox to hatch for better dependency management and testing.
- **Visualization**: Enhanced feature interaction plotting with improved outlier handling and IQR multiplier controls.
- **Documentation**: Improved documentation across multiple modules for better clarity and usability.
- **Dependencies**: Updated package dependencies.

### Fixed

- Fixed sklearn tags problem in mocking tests.
- Minor fixes and improvements across the codebase.

## [1.8.1] - 2025-01-08

### Added

- **Statistics Functions**: Added `safe_percentile` and `extract_statistics_dataframe_per_label` methods, including
  comprehensive tests and documentation.
- **Correlation Removal**: Removed all correlation calculations from `get_correlated_features`,
  `visualize_correlations`, and `plot_correlation_dendrogram`.
- Added support for Github Actions in tox.

### Changed

- **Feature Importance Plot**: Updated to comply with scikit-learn conventions, improve type handling, and sort features
  by importance in descending order.
- Updated package versions in requirements files.
- **API Change**: Changed the signature of `preprocess::plot_features_interaction`.
- Improved documentation using Claude AI and updated README.md.

### Fixed

- Fixed imports for `plot_correlation_dendrogram`.
- Fixed various test issues.
- Fixed documentation inconsistencies.
- Temporarily excluded kaleido from tests.
- minor changes

## [1.8.0] - 2024-10-08

### Added

- **GitHub Actions**: Implemented as the primary CI/CD infrastructure, replacing TravisCI.
- **ROC and Precision-Recall Curves**: Introduced new functions to generate ROC and Precision-Recall curves with
  threshold annotations using Plotly figures.

### Changed

- **Testing Infrastructure**: Switched from `nose` to `pytest-mpl` for testing plots, ensuring better compatibility
  and features.
- **Codebase, Tests, Readme, and Documentation**: Refactored using Claude 3.5 Sonnet to improve readability,
  maintainability, and overall quality.

### Fixed

- **Coveralls Integration**: Restored Coveralls integration to track code coverage and ensure high-quality code.
- **xai::generate_decision_paths**: Deprecated the method and recommended using `sklearn.tree.export_text` as a more
  suitable alternative.
- minor changes

## [1.7.4] - 2024-09-12
### Changed
- Updated Matplotlib version to accommodate the change of xticks now returning a list of a numpy's ndarry.
### Fixed
- Tests
- minor changes

## [1.7.3] - 2024-02-06
### Changed
- update packages and supported python version
### Fixed
- minor changes

## [1.7] - 2020-09-16
### Added
- xai::plot_features_importance method that visualize into bar chart the feature importance.
- a new module named `unsupervised` was added. The module contains methods that calculate and/or visualize evaluation 
performance of an unsupervised model.
- unsupervised::plot_cluster_cardinality method that plots the number of points per cluster as a bar chart.
- unsupervised::plot_cluster_magnitude method that plots the Total Point-to-Centroid Distance per cluster as a bar 
chart.
- unsupervised::plot_magnitude_vs_cardinality method plots the cardinality vs. magnitude as a scatter plot.
- unsupervised::plot_loss_vs_cluster_number method that plots the graph which helps to find the optimum parameter ``k``
for KMeans.
### Changed
- deprecated xai::draw_tree. Use sklearn.tree.plot_tree instead.
- requirements dependencies.
### Fixed
- minor changes

## [1.6.3] - 2020-07-09
### Added
- code examples to README.md
### Changed
- visualization_aids module was merged into the preprocess module.
### Fixed
- avoid FutureWarning due to sklearn version upgrade (Pass labels=[1, 0], pos_label=0, average=binary, sample_weight=None as keyword args. From version 0.25 passing these as positional arguments will result in an error).
- fixed docs
- minor changes

## [1.6.2] - 2020-07-02
### Added
- visualization_aids::visualize_feature method that visualize one feature distribution.
- metrics::visualize_accuracy_grouped_by_probability method that visualize accuracy stacked by probability.
### Changed
- visualization_aids::visualize_features was deprecated.
### Fixed
- Ravel y_train in metrics::plot_metric_growth_per_labeled_instances if the shape is (n_sample, 1) to avoid DataConversionWarning (A column-vector y was passed when a 1d array was expected. Please change the shape of y to (n_samples,), for example using ravel().)
- minor changes

## [1.6.1] - 2020-06-21
### Added
- visualization_aids::plot_features_relationship added support for datetime features.
- visualization_aids::plot_correlation_dendrogram method that plots correlation dendrogram.
### Changed
- Moved visualization_aids::draw_tree and visualization_aids::draw_dot_data to xai module.
- Redesign README.md file
### Fixed
- Converting bool features in visualization_aids::plot_features_relationship to avoid RuntimeWarning from numpy (Converting input from bool to <class 'numpy.uint8'> for compatibility.)
- minor changes

## [1.6] - 2020-06-14
### Added
- visualization_aids::visualize_correlations function that plot heatmap of features' correlations.
- visualization_aids::plot_features_relationship function that plot the shared distribution of two features.
- documentation for the new methods.
### Changed
- requirements dependencies.
- visualization_aids::generate_decision_paths moved to xai::generate_decision_paths.
- visualization_aids::visualize_features changed parameter name frame to data.
- styling in the readme file.
### Fixed
- documentation fixes.
- tests fixes.
- minor changes

## [1.5] - 2020-01-08
### Added
 - strings::extract_significant_terms_from_subset function that extract significant terms from a data subset like 
 elasticsearch significant_text aggregation.
 - automated testing and code coverage.
 - deployment to conda.
### Changed
- confusion matrix image in read me converted to a github link.
- strings::append_tags_to_frame added parameters max_features, lowercase and tokenizer.
- visualization_aids::plot_metric_growth_per_labeled_instances moved to metrics.
### Fixed
- minor changes

## [1.4.1] - 2019-12-26
### Added

### Changed

### Fixed
- minor changes

## [1.4] - 2019-12-26
### Added
- visualization_aids::plot_metric_growth_per_labeled_instances function that plot given metric change where the amount 
of labeled instances increase.
- visualization_aids::print_decision_paths can now receives a char for indentation markings.
- metrics::plot_confusion_matrix receives more seaborn parameters for better control over plotting.
- visualization_aids::draw_dot_data function that plot Graphviz's dot data.
### Changed
- package name renamed to ```data_science_utils```.
- visualization_aids::print_decision_paths default indent char changed from "  " to "\t".
- rewrite README.md
- revamp documentation with ```read the docs``` theme.
### Fixed
- package description and keywords
- minor changes

## [1.3] - 2019-12-10
### Added
- visualization_aids::visualize_features added parameters: features: list of feature to visualize, 
num_columns: number of columns in the grid, and remove_na: True to ignore NA values when plotting; False otherwise.
### Changed
- visualization_aids::draw_tree changed signature to matplotlib coding style 
(see [matplotlib Usage Guide](https://matplotlib.org/tutorials/introductory/usage.html#coding-styles)).
- all drawing method now return matplotlib.axes.Axes instead of matplotlib.pyplot.Figure.
### Fixed
- Revert import change of sklearn.tree.tree to sklearn.tree due to FutureWarning.


## [1.2] - 2019-12-09
### Added
- visualization_aids::print_decision_paths a method that converts decision tree to a python function.
### Changed
- visualization_aids::draw_tree parameter features_names changed to feature_names.
- visualization_aids::draw_tree parameters feature_names and class_names received default value.
### Fixed
- Changed import of sklearn.tree.tree to sklearn.tree due to FutureWarning.

## [1.1] - 2019-11-20
### Added
- added matplotlib testing
### Changed
- removed metrics::plot_precision_recall and metrics::plot_roc_curve due duplication with Yellowbrick package
- changed metrics::print_confusion_matrix to plot_confusion_matrix which returns a matplotlib figure
- visualization_aids now do not require ipython
- visualization_aids returns matplotlib figure objects
- metrics returns matplotlib figure objects
### Fixed
- docs
- minor changes

## [1.0.4] - 2019-11-19
### Added
- added install_requires, python_requires and license in setup.py
- added changelog
### Changed
- add version dependencies to requirements
- changed tox virtualenv
- changed classifiers in setup.py
### Fixed
- fix tests for strings
- minor changes

## [1.0.3] - 2019-09-23
### Added

### Changed

### Fixed
- handle DeprecationWarning when using visualization_aids::draw_tree
- fix tests for strings

## [1.0.2] - 2018-12-03
### Added
- added method for feature visualization as visualization_aids::visualize_features
### Changed
- updated syntax for dropping index in preprocess::get_correlated_features
- updated documentation for new feature visualization in visualization_aids::visualize_features
### Fixed

## [1.0.1] - 2018-09-24
### Added
- added module preprocess
- documentation for modules metrics, preprocess, strings and visualization_aids
### Changed
 
### Fixed
- minor changes to setup.py

## [1.0] - 2018-09-23
### Added
- Initial release:
    - created the metrics, strings and visualization modules
### Changed
 
### Fixed
