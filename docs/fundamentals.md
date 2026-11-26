# Deep learning fundamentals

Run `.\.venv\Scripts\python research/fundamentals.py` in PowerShell or `%run research/fundamentals.py` in Colab. The exercise uses a 4×4 synthetic image. Work through the first output cell before running it.

The upper-left patch is [[1,2],[5,6]]. A 2×2 kernel [[1,0],[0,-1]] gives 1−6=−5. Sliding by one pixel with valid padding yields a 3×3 feature map. For input width W, kernel K, padding P on both sides and stride S, output width is floor((W+2P−K)/S)+1. With same padding and stride one, spatial width is preserved. Each learned kernel measures a different pattern with the same coefficients at every location. This weight sharing reduces parameter count compared with a dense layer over all pixels.

The exercise flips the response sign then applies ReLU max(0,x). A 2×2 max pool takes the strongest nearby response; its stride determines the downsampling. Global average pooling instead collapses each full spatial channel to one value, preserving channel count. This produces five in the worked example. The scalar head computes z=5w. Sigmoid maps it to a score. At w=0 and positive label y=1 the score is 0.5. Binary cross-entropy is −y log(p)−(1−y) log(1−p). Its derivative with respect to the logit is p−y. The chain rule gives dL/dw=(0.5−1)×5=−2.5. One SGD update with step size 0.1 produces w=0.25, which lowers the loss. Logit-based implementations compute the same objective with better numerical stability.

Forward propagation computes intermediate activations; backpropagation applies the chain rule in reverse. Adam adapts updates using running estimates of gradient mean and squared magnitude. Batch normalization learns an affine transform after standardizing activations with batch statistics during fitting and stored statistics during inference. Dropout randomly masks some activations during fitting, discouraging reliance on individual units. Track validation loss to detect excessive regularization or overfitting.

## From the exercise to VGG16

The ImageNet backbone uses successive 3×3 convolutions. For a 224×224×3 input, five stride-two pools produce 7×7×512 features. Global average pooling gives 512 values, then one dense logit uses 513 trainable parameters including bias. Keeping the original ImageNet dense classifier would add parameters and predict the wrong classes. A global average head reduces memory but loses spatial detail; Grad-CAM uses a convolutional map upstream of pooling. HOG features offer an interpretable handcrafted comparator. A scratch CNN learns domain features directly but has fewer training examples than were available for ImageNet pretraining.

## Interview questions

**Why freeze the backbone first?** The new head begins untrained. Updating the whole network immediately lets its early gradients perturb reusable features. Fit the head, then train a selected upper block at a lower learning rate.

**Does a falling training loss establish generalization?** No. The optimizer is explicitly minimizing that loss. Compare group-independent validation performance, operating characteristics and calibration; reserve the test partition for the frozen decision.

**Why keep logits available?** Stable cross-entropy works directly on logits. A saturated sigmoid can attenuate gradients when visualizing class-sensitive spatial features.
