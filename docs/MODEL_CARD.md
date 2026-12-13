---
license: agpl-3.0
pipeline_tag: object-detection
library_name: onnx
base_model: Ultralytics/YOLOv8
base_model_relation: finetune
datasets:
- keremberke/license-plate-object-detection
metrics:
- map
- precision
- recall
- f1
tags:
- onnx
- onnxruntime
- yolov8
- object-detection
- license-plate-detection
- thai-license-plates
- thailand
- int8
- fp32
- cpu
model-index:
- name: plate-320-int8
  results:
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: CMU Thailand License Plates v1 (valid)
      type: cmu-thailand-license-plates-v1
      split: valid
    metrics:
    - type: map50
      name: mAP@50
      value: 0.9993
      verified: false
    - type: map75
      name: mAP@75
      value: 0.9289
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.7946
      verified: false
    - type: ar100
      name: AR@100
      value: 0.8231
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 1.0
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 0.9808
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.9903
      verified: false
    source:
      name: benchmarks/results/accuracy.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/accuracy.json
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: CMU Thailand License Plates v1 (test)
      type: cmu-thailand-license-plates-v1
      split: test
    metrics:
    - type: map50
      name: mAP@50
      value: 1.0
      verified: false
    - type: map75
      name: mAP@75
      value: 1.0
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.7595
      verified: false
    - type: ar100
      name: AR@100
      value: 0.8
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 1.0
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 1.0
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 1.0
      verified: false
    source:
      name: benchmarks/results/accuracy.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/accuracy.json
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: Vehicle Registration Plates v1 (test, zero-shot)
      type: keremberke/license-plate-object-detection
      split: test
      revision: a51194c739991abb50ac8afe14704aa99a66cf51
    metrics:
    - type: map50
      name: mAP@50
      value: 0.6896
      verified: false
    - type: map75
      name: mAP@75
      value: 0.302
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.334
      verified: false
    - type: ar100
      name: AR@100
      value: 0.4734
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.8588
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 0.5665
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.6827
      verified: false
    source:
      name: benchmarks/results/external.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/external.json
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: AU Parking v4 (test, all, zero-shot)
      type: au-parking-v4
      split: test
    metrics:
    - type: map50
      name: mAP@50
      value: 0.1155
      verified: false
    - type: map75
      name: mAP@75
      value: 0.0905
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.0769
      verified: false
    - type: ar100
      name: AR@100
      value: 0.088
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.6692
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 0.106
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.1829
      verified: false
    source:
      name: benchmarks/results/external.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/external.json
- name: plate-320-fp32
  results:
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: CMU Thailand License Plates v1 (valid)
      type: cmu-thailand-license-plates-v1
      split: valid
    metrics:
    - type: map50
      name: mAP@50
      value: 0.9993
      verified: false
    - type: map75
      name: mAP@75
      value: 0.9547
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.7961
      verified: false
    - type: ar100
      name: AR@100
      value: 0.8288
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 1.0
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 0.9615
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.9804
      verified: false
    source:
      name: benchmarks/results/accuracy.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/accuracy.json
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: CMU Thailand License Plates v1 (test)
      type: cmu-thailand-license-plates-v1
      split: test
    metrics:
    - type: map50
      name: mAP@50
      value: 1.0
      verified: false
    - type: map75
      name: mAP@75
      value: 1.0
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.781
      verified: false
    - type: ar100
      name: AR@100
      value: 0.8
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 1.0
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 1.0
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 1.0
      verified: false
    source:
      name: benchmarks/results/accuracy.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/accuracy.json
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: Vehicle Registration Plates v1 (test, zero-shot)
      type: keremberke/license-plate-object-detection
      split: test
      revision: a51194c739991abb50ac8afe14704aa99a66cf51
    metrics:
    - type: map50
      name: mAP@50
      value: 0.6719
      verified: false
    - type: map75
      name: mAP@75
      value: 0.2877
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.3278
      verified: false
    - type: ar100
      name: AR@100
      value: 0.4725
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.8305
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 0.5488
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.6609
      verified: false
    source:
      name: benchmarks/results/external.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/external.json
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: AU Parking v4 (test, all, zero-shot)
      type: au-parking-v4
      split: test
    metrics:
    - type: map50
      name: mAP@50
      value: 0.1159
      verified: false
    - type: map75
      name: mAP@75
      value: 0.0932
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.0779
      verified: false
    - type: ar100
      name: AR@100
      value: 0.0883
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.6741
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 0.1083
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.1867
      verified: false
    source:
      name: benchmarks/results/external.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/external.json
- name: plate-256-int8
  results:
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: CMU Thailand License Plates v1 (valid)
      type: cmu-thailand-license-plates-v1
      split: valid
    metrics:
    - type: map50
      name: mAP@50
      value: 0.9959
      verified: false
    - type: map75
      name: mAP@75
      value: 0.9738
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.7743
      verified: false
    - type: ar100
      name: AR@100
      value: 0.8212
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.9623
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 0.9808
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.9714
      verified: false
    source:
      name: benchmarks/results/accuracy.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/accuracy.json
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: CMU Thailand License Plates v1 (test)
      type: cmu-thailand-license-plates-v1
      split: test
    metrics:
    - type: map50
      name: mAP@50
      value: 1.0
      verified: false
    - type: map75
      name: mAP@75
      value: 1.0
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.8
      verified: false
    - type: ar100
      name: AR@100
      value: 0.8
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 1.0
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 1.0
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 1.0
      verified: false
    source:
      name: benchmarks/results/accuracy.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/accuracy.json
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: Vehicle Registration Plates v1 (test, zero-shot)
      type: keremberke/license-plate-object-detection
      split: test
      revision: a51194c739991abb50ac8afe14704aa99a66cf51
    metrics:
    - type: map50
      name: mAP@50
      value: 0.6662
      verified: false
    - type: map75
      name: mAP@75
      value: 0.3097
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.3484
      verified: false
    - type: ar100
      name: AR@100
      value: 0.4827
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.8047
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 0.5754
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.671
      verified: false
    source:
      name: benchmarks/results/external.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/external.json
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: AU Parking v4 (test, all, zero-shot)
      type: au-parking-v4
      split: test
    metrics:
    - type: map50
      name: mAP@50
      value: 0.1156
      verified: false
    - type: map75
      name: mAP@75
      value: 0.0951
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.0755
      verified: false
    - type: ar100
      name: AR@100
      value: 0.0881
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.6692
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 0.106
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.1829
      verified: false
    source:
      name: benchmarks/results/external.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/external.json
- name: plate-256-fp32
  results:
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: CMU Thailand License Plates v1 (valid)
      type: cmu-thailand-license-plates-v1
      split: valid
    metrics:
    - type: map50
      name: mAP@50
      value: 0.9947
      verified: false
    - type: map75
      name: mAP@75
      value: 0.9727
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.7828
      verified: false
    - type: ar100
      name: AR@100
      value: 0.8269
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.9623
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 0.9808
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.9714
      verified: false
    source:
      name: benchmarks/results/accuracy.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/accuracy.json
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: CMU Thailand License Plates v1 (test)
      type: cmu-thailand-license-plates-v1
      split: test
    metrics:
    - type: map50
      name: mAP@50
      value: 1.0
      verified: false
    - type: map75
      name: mAP@75
      value: 1.0
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.7903
      verified: false
    - type: ar100
      name: AR@100
      value: 0.8
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 1.0
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 1.0
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 1.0
      verified: false
    source:
      name: benchmarks/results/accuracy.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/accuracy.json
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: Vehicle Registration Plates v1 (test, zero-shot)
      type: keremberke/license-plate-object-detection
      split: test
      revision: a51194c739991abb50ac8afe14704aa99a66cf51
    metrics:
    - type: map50
      name: mAP@50
      value: 0.6715
      verified: false
    - type: map75
      name: mAP@75
      value: 0.3269
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.3529
      verified: false
    - type: ar100
      name: AR@100
      value: 0.484
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.7985
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 0.5798
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.6718
      verified: false
    source:
      name: benchmarks/results/external.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/external.json
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: AU Parking v4 (test, all, zero-shot)
      type: au-parking-v4
      split: test
    metrics:
    - type: map50
      name: mAP@50
      value: 0.1142
      verified: false
    - type: map75
      name: mAP@75
      value: 0.0928
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.0738
      verified: false
    - type: ar100
      name: AR@100
      value: 0.0851
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.5948
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 0.1083
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.1833
      verified: false
    source:
      name: benchmarks/results/external.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/external.json
- name: vrp-256-int8
  results:
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: Vehicle Registration Plates v1 (test)
      type: keremberke/license-plate-object-detection
      split: test
      revision: a51194c739991abb50ac8afe14704aa99a66cf51
    metrics:
    - type: map50
      name: mAP@50
      value: 0.9635
      verified: false
    - type: map75
      name: mAP@75
      value: 0.8131
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.6795
      verified: false
    - type: ar100
      name: AR@100
      value: 0.7186
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.9117
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 0.9612
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.9358
      verified: false
    source:
      name: benchmarks/results/vrp-test.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/vrp-test.json
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: CMU Thailand License Plates v1 (valid, transfer)
      type: cmu-thailand-license-plates-v1
      split: valid
    metrics:
    - type: map50
      name: mAP@50
      value: 0.9989
      verified: false
    - type: map75
      name: mAP@75
      value: 0.639
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.5645
      verified: false
    - type: ar100
      name: AR@100
      value: 0.6385
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.8125
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 1.0
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.8966
      verified: false
    source:
      name: benchmarks/results/reference.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/reference.json
- name: vrp-256-fp32
  results:
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: Vehicle Registration Plates v1 (test)
      type: keremberke/license-plate-object-detection
      split: test
      revision: a51194c739991abb50ac8afe14704aa99a66cf51
    metrics:
    - type: map50
      name: mAP@50
      value: 0.9639
      verified: false
    - type: map75
      name: mAP@75
      value: 0.8262
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.6834
      verified: false
    - type: ar100
      name: AR@100
      value: 0.7218
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.9154
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 0.9601
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.9372
      verified: false
    source:
      name: benchmarks/results/vrp-test.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/vrp-test.json
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: CMU Thailand License Plates v1 (valid, transfer)
      type: cmu-thailand-license-plates-v1
      split: valid
    metrics:
    - type: map50
      name: mAP@50
      value: 0.9989
      verified: false
    - type: map75
      name: mAP@75
      value: 0.6577
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.5768
      verified: false
    - type: ar100
      name: AR@100
      value: 0.6442
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.8254
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 1.0
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.9043
      verified: false
    source:
      name: benchmarks/results/reference.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/reference.json
- name: vrp-320-int8
  results:
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: Vehicle Registration Plates v1 (test)
      type: keremberke/license-plate-object-detection
      split: test
      revision: a51194c739991abb50ac8afe14704aa99a66cf51
    metrics:
    - type: map50
      name: mAP@50
      value: 0.9704
      verified: false
    - type: map75
      name: mAP@75
      value: 0.8097
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.6886
      verified: false
    - type: ar100
      name: AR@100
      value: 0.7269
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.9308
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 0.969
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.9495
      verified: false
    source:
      name: benchmarks/results/vrp-test.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/vrp-test.json
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: CMU Thailand License Plates v1 (valid, transfer)
      type: cmu-thailand-license-plates-v1
      split: valid
    metrics:
    - type: map50
      name: mAP@50
      value: 1.0
      verified: false
    - type: map75
      name: mAP@75
      value: 0.5417
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.5466
      verified: false
    - type: ar100
      name: AR@100
      value: 0.6269
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.7429
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 1.0
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.8525
      verified: false
    source:
      name: benchmarks/results/reference.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/reference.json
- name: vrp-320-fp32
  results:
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: Vehicle Registration Plates v1 (test)
      type: keremberke/license-plate-object-detection
      split: test
      revision: a51194c739991abb50ac8afe14704aa99a66cf51
    metrics:
    - type: map50
      name: mAP@50
      value: 0.9741
      verified: false
    - type: map75
      name: mAP@75
      value: 0.8185
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.6902
      verified: false
    - type: ar100
      name: AR@100
      value: 0.7273
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.9318
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 0.9701
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.9506
      verified: false
    source:
      name: benchmarks/results/vrp-test.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/vrp-test.json
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: CMU Thailand License Plates v1 (valid, transfer)
      type: cmu-thailand-license-plates-v1
      split: valid
    metrics:
    - type: map50
      name: mAP@50
      value: 1.0
      verified: false
    - type: map75
      name: mAP@75
      value: 0.5836
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.5431
      verified: false
    - type: ar100
      name: AR@100
      value: 0.6212
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.7761
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 1.0
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.8739
      verified: false
    source:
      name: benchmarks/results/reference.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/reference.json
- name: vrp-480-int8
  results:
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: Vehicle Registration Plates v1 (test)
      type: keremberke/license-plate-object-detection
      split: test
      revision: a51194c739991abb50ac8afe14704aa99a66cf51
    metrics:
    - type: map50
      name: mAP@50
      value: 0.979
      verified: false
    - type: map75
      name: mAP@75
      value: 0.8582
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.7028
      verified: false
    - type: ar100
      name: AR@100
      value: 0.7394
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.9693
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 0.9789
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.9741
      verified: false
    source:
      name: benchmarks/results/vrp-test.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/vrp-test.json
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: CMU Thailand License Plates v1 (valid, transfer)
      type: cmu-thailand-license-plates-v1
      split: valid
    metrics:
    - type: map50
      name: mAP@50
      value: 0.9931
      verified: false
    - type: map75
      name: mAP@75
      value: 0.5164
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.5376
      verified: false
    - type: ar100
      name: AR@100
      value: 0.6058
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.8
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 1.0
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.8889
      verified: false
    source:
      name: benchmarks/results/reference.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/reference.json
- name: vrp-480-fp32
  results:
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: Vehicle Registration Plates v1 (test)
      type: keremberke/license-plate-object-detection
      split: test
      revision: a51194c739991abb50ac8afe14704aa99a66cf51
    metrics:
    - type: map50
      name: mAP@50
      value: 0.9792
      verified: false
    - type: map75
      name: mAP@75
      value: 0.8578
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.7054
      verified: false
    - type: ar100
      name: AR@100
      value: 0.7429
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.9682
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 0.9778
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.973
      verified: false
    source:
      name: benchmarks/results/vrp-test.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/vrp-test.json
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: CMU Thailand License Plates v1 (valid, transfer)
      type: cmu-thailand-license-plates-v1
      split: valid
    metrics:
    - type: map50
      name: mAP@50
      value: 0.9931
      verified: false
    - type: map75
      name: mAP@75
      value: 0.4996
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.543
      verified: false
    - type: ar100
      name: AR@100
      value: 0.6135
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.8
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 1.0
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.8889
      verified: false
    source:
      name: benchmarks/results/reference.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/reference.json
- name: vrp-640-int8
  results:
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: Vehicle Registration Plates v1 (test)
      type: keremberke/license-plate-object-detection
      split: test
      revision: a51194c739991abb50ac8afe14704aa99a66cf51
    metrics:
    - type: map50
      name: mAP@50
      value: 0.9871
      verified: false
    - type: map75
      name: mAP@75
      value: 0.8513
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.7066
      verified: false
    - type: ar100
      name: AR@100
      value: 0.7466
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.9426
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 0.9823
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.962
      verified: false
    source:
      name: benchmarks/results/vrp-test.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/vrp-test.json
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: CMU Thailand License Plates v1 (valid, transfer)
      type: cmu-thailand-license-plates-v1
      split: valid
    metrics:
    - type: map50
      name: mAP@50
      value: 0.9921
      verified: false
    - type: map75
      name: mAP@75
      value: 0.3794
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.4895
      verified: false
    - type: ar100
      name: AR@100
      value: 0.5712
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.7429
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 1.0
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.8525
      verified: false
    source:
      name: benchmarks/results/reference.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/reference.json
- name: vrp-640-fp32
  results:
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: Vehicle Registration Plates v1 (test)
      type: keremberke/license-plate-object-detection
      split: test
      revision: a51194c739991abb50ac8afe14704aa99a66cf51
    metrics:
    - type: map50
      name: mAP@50
      value: 0.9869
      verified: false
    - type: map75
      name: mAP@75
      value: 0.8592
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.7084
      verified: false
    - type: ar100
      name: AR@100
      value: 0.7476
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.9386
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 0.9834
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.9605
      verified: false
    source:
      name: benchmarks/results/vrp-test.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/vrp-test.json
  - task:
      type: object-detection
      name: Object Detection
    dataset:
      name: CMU Thailand License Plates v1 (valid, transfer)
      type: cmu-thailand-license-plates-v1
      split: valid
    metrics:
    - type: map50
      name: mAP@50
      value: 0.989
      verified: false
    - type: map75
      name: mAP@75
      value: 0.4211
      verified: false
    - type: map
      name: mAP@50-95
      value: 0.5015
      verified: false
    - type: ar100
      name: AR@100
      value: 0.575
      verified: false
    - type: precision
      name: Precision (score > 0.05)
      value: 0.7222
      verified: false
    - type: recall
      name: Recall (score > 0.05)
      value: 1.0
      verified: false
    - type: f1
      name: F1 (score > 0.05)
      value: 0.8387
      verified: false
    source:
      name: benchmarks/results/reference.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/reference.json
---

# Thai plate detector

The Thai plate detector is a single-class [YOLOv8n](https://github.com/ultralytics/ultralytics) model for license plate localization. Each detection consists of a bounding box and a confidence score for the class `plate` (ID 0). Character recognition requires a separate OCR model.

Six checkpoints were fine-tuned from COCO-pretrained `yolov8n.pt`. Two use [CMU Thailand License Plates v1](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl) at input resolutions of 256 × 256 and 320 × 320. Four use [Vehicle Registration Plates v1](https://universe.roboflow.com/augmented-startups/vehicle-registration-plates-trudk/dataset/1) at 256 × 256, 320 × 320, 480 × 480 and 640 × 640.

Each checkpoint has two ONNX exports (opset 17), FP32 and statically quantized INT8. All 12 exports have 3,005,827 learned parameters after batch normalization fusion. The Python API and CLI use single-threaded ONNX Runtime on CPU and default to `plate-320-int8.onnx`.

> **Source:** Maintained at [`docs/MODEL_CARD.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/MODEL_CARD.md) in the [GitHub repository](https://github.com/imsobluu/thai-plate-detector) and published verbatim as the Hugging Face model card on [`imsobluu/thai-plate-detector`](https://huggingface.co/imsobluu/thai-plate-detector).

## Model details

| Property | Value |
|---|---|
| **Task** | Single-class object detection (`plate`, label ID `0`) |
| **Base architecture** | [Ultralytics YOLOv8n](https://github.com/ultralytics/ultralytics) (`yolov8n.pt`, COCO pretrained; `3,005,827` fused learned parameters) |
| **Checkpoints / exports** | `6` fine-tuned checkpoints (`2` CMU + `4` VRP) exported as `12` ONNX artifacts (`6` FP32 + `6` static QDQ INT8) |
| **CMU downloads** | [`plate-320-int8.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/plate-320-int8.onnx) *(default)*, [`plate-320-fp32.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/plate-320-fp32.onnx), [`plate-256-int8.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/plate-256-int8.onnx), [`plate-256-fp32.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/plate-256-fp32.onnx) |
| **VRP downloads** | [`vrp-256-int8.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-256-int8.onnx), [`vrp-256-fp32.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-256-fp32.onnx), [`vrp-320-int8.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-320-int8.onnx), [`vrp-320-fp32.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-320-fp32.onnx), [`vrp-480-int8.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-480-int8.onnx), [`vrp-480-fp32.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-480-fp32.onnx), [`vrp-640-int8.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-640-int8.onnx), [`vrp-640-fp32.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-640-fp32.onnx) |
| **Export format** | ONNX opset 17; static MinMax QDQ INT8 (`QInt8` activations, symmetric per-channel `QInt8` weights on `63/64` `Conv` nodes; `/model.22/dfl/conv/Conv` kept in FP32) and FP32 |
| **Input tensor** | `images`: `float32` NCHW `[1, 3, S, S]` (`S ∈ {256, 320, 480, 640}`), RGB, bilinear aspect-preserving resize centered on `(114, 114, 114)` padding, scaled by `1 / 255` |
| **Output tensor** | `output0`: `float32` `[1, 5, N]` (`N = 1344` at `256`, `2100` at `320`, `4725` at `480`, `8400` at `640`), channels `[cx, cy, w, h, score]` in input-tensor pixels |
| **Inference runtime** | ONNX Runtime CPU (`onnxruntime==1.31.1`, `CPUExecutionProvider`, `1` intra/inter thread, `ORT_SEQUENTIAL`, spinning disabled) |
| **CMU training data** | [CMU Thailand License Plates v1](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); `141` train / `142` boxes used for training and INT8 calibration; `52` valid; `7` test held out) |
| **VRP training data** | [Vehicle Registration Plates v1](https://universe.roboflow.com/augmented-startups/vehicle-registration-plates-trudk/dataset/1) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) via [`keremberke/license-plate-object-detection`](https://huggingface.co/datasets/keremberke/license-plate-object-detection/tree/a51194c739991abb50ac8afe14704aa99a66cf51/data) (`6,176` deduplicated train; `1,765` valid; `882` test held out; `160` letterboxed train images for INT8 calibration) |
| **Integrity manifest** | [`SHA256SUMS`](https://github.com/imsobluu/thai-plate-detector/blob/main/SHA256SUMS) (verified by [`detect.py`](https://github.com/imsobluu/thai-plate-detector/blob/main/detect.py) before session creation) |
| **License** | [GNU AGPL v3](https://github.com/imsobluu/thai-plate-detector/blob/main/LICENSE) |
| **Repositories** | [GitHub (`imsobluu/thai-plate-detector`)](https://github.com/imsobluu/thai-plate-detector) · [Hugging Face (`imsobluu/thai-plate-detector`)](https://huggingface.co/imsobluu/thai-plate-detector) |

## Model variants and tradeoff summary

![Overview of all twelve ONNX exports on public VRP test accuracy and model footprint](https://raw.githubusercontent.com/imsobluu/thai-plate-detector/main/docs/overview.svg)

Every row below reports measured properties of the shipped ONNX file, generated from [`benchmarks/results/`](https://github.com/imsobluu/thai-plate-detector/tree/main/benchmarks/results). Shared latency and peak RSS come from the single-pass 52-image CMU v1 validation container benchmark ([`benchmarks/results/reference.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/reference.json), [`docs/REFERENCE.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/REFERENCE.md); `0.5 vCPU`, `512 MiB` RAM, no swap, one ORT CPU thread, two warmups, JPEG decode through top-3 postprocessing). VRP test accuracy (`882` images, `902` plates) comes from [`benchmarks/results/external.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/external.json) for CMU exports (zero-shot) and [`benchmarks/results/vrp-test.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/vrp-test.json) for VRP exports (in-domain test). CMU validation accuracy (`52` images, `52` plates) comes from [`benchmarks/results/reference.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/reference.json) (matching [`benchmarks/results/accuracy.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/accuracy.json) for CMU exports).

<!-- BEGIN GENERATED: unified-models-hf -->
| Download | Family | Size (MiB) | Conv GFLOPs | CMU valid AP50 / AP50–95 | VRP test AP50 / AP50–95 | VRP P / R / F1 (`> 0.05`) | Shared CMU-52 mean / p95 (ms) | Shared CMU-52 Peak RSS (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [`plate-320-int8`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/plate-320-int8.onnx) *(default)* | CMU | 3.17 | 2.021 | 99.93% / 79.46% | 68.96% / 33.40% | 85.88% / 56.65% / 68.27% | 42.8 / 83.4 | 94.7 |
| [`plate-320-fp32`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/plate-320-fp32.onnx) | CMU | 11.55 | 2.021 | 99.93% / 79.61% | 67.19% / 32.78% | 83.05% / 54.88% / 66.09% | 82.5 / 100.9 | 107.9 |
| [`plate-256-int8`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/plate-256-int8.onnx) | CMU | 3.15 | 1.293 | 99.59% / 77.43% | 66.62% / 34.84% | 80.47% / 57.54% / 67.10% | 43.0 / 96.5 | 91.8 |
| [`plate-256-fp32`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/plate-256-fp32.onnx) | CMU | 11.54 | 1.293 | 99.47% / 78.28% | 67.15% / 35.29% | 79.85% / 57.98% / 67.18% | 53.1 / 87.8 | 102.8 |
| [`vrp-256-int8`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-256-int8.onnx) | VRP | 3.15 | 1.293 | 99.89% / 56.45% | 96.35% / 67.95% | 91.17% / 96.12% / 93.58% | 31.2 / 65.0 | 91.9 |
| [`vrp-256-fp32`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-256-fp32.onnx) | VRP | 11.54 | 1.293 | 99.89% / 57.68% | 96.39% / 68.34% | 91.54% / 96.01% / 93.72% | 59.8 / 93.3 | 102.8 |
| [`vrp-320-int8`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-320-int8.onnx) | VRP | 3.17 | 2.021 | 100.00% / 54.66% | 97.04% / 68.86% | 93.08% / 96.90% / 94.95% | 37.2 / 74.5 | 94.6 |
| [`vrp-320-fp32`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-320-fp32.onnx) | VRP | 11.55 | 2.021 | 100.00% / 54.31% | 97.41% / 69.02% | 93.18% / 97.01% / 95.06% | 73.9 / 101.7 | 108.1 |
| [`vrp-480-int8`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-480-int8.onnx) | VRP | 3.22 | 4.547 | 99.31% / 53.76% | 97.90% / 70.28% | 96.93% / 97.89% / 97.41% | 77.8 / 99.1 | 112.8 |
| [`vrp-480-fp32`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-480-fp32.onnx) | VRP | 11.60 | 4.547 | 99.31% / 54.30% | 97.92% / 70.54% | 96.82% / 97.78% / 97.30% | 175.2 / 225.2 | 124.3 |
| [`vrp-640-int8`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-640-int8.onnx) | VRP | 3.29 | 8.083 | 99.21% / 48.95% | 98.71% / 70.66% | 94.26% / 98.23% / 96.20% | 127.9 / 183.2 | 144.0 |
| [`vrp-640-fp32`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-640-fp32.onnx) | VRP | 11.67 | 8.083 | 98.90% / 50.15% | 98.69% / 70.84% | 93.86% / 98.34% / 96.05% | 259.9 / 306.6 | 148.0 |
<!-- END GENERATED: unified-models-hf -->

- **Parameters and nominal compute:** All 12 exports share **3,005,827 fused learned parameters** (`3,000,432` Conv weights and `5,395` Conv biases across `63` learned `Conv` nodes; excludes the fixed `16`-element FP32 DFL projection `/model.22/dfl/conv/Conv`, QDQ scales/zero-points, and graph constants). Nominal batch-1 Conv-only compute (`1 MAC = 2 FLOPs`, decimal `1e9`): `0.647 GMAC` (`1.293 GFLOPs`) at `256`, `1.010 GMAC` (`2.021 GFLOPs`) at `320`, `2.273 GMAC` (`4.547 GFLOPs`) at `480`, and `4.041 GMAC` (`8.083 GFLOPs`) at `640` ([`complexity.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/complexity.json), [`vrp-complexity.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/vrp-complexity.json)).
- **Training-split overlap by family:** CMU validation (`52` images) is **in-domain** for the four CMU exports (used for checkpoint selection and threshold analysis) and a **transfer evaluation** for the eight VRP exports and RT-DETRv2. VRP test (`882` images, `902` plates) is an **in-domain held-out test split** for the eight VRP exports and a **zero-shot external evaluation** for the four CMU exports. Differences across families reflect dataset domain and training size (`6,176` vs `141` images) as well as input resolution.
- **Timing protocol separation:** Shared single-pass CMU-52 timing is detailed in [`docs/REFERENCE.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/REFERENCE.md) (with `52` samples, `p95` is sensitive to `0.5 vCPU` quota throttling). Historical two-pass timings comparing CMU exports against Open Image Models YOLOv9-T (`118` pooled CMU samples including ZIP read) are reported separately in [`docs/BENCHMARKS.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/BENCHMARKS.md).

### Selection guide

| Operating constraint | Primary candidate | Summary evidence |
|---|---|---|
| Balanced accuracy, precision, and CPU latency on varied vehicles | `vrp-480-int8.onnx` | Highest VRP test F1 (`97.41%`, `28` FP), `97.90%` AP50, `70.28%` AP50–95, `53.50%` small-plate AP50–95; `77.8 ms` mean / `112.8 MiB` RSS on shared CMU-52 timing. |
| Maximum recall and small-plate localization | `vrp-640-int8.onnx` (or `fp32`) | Highest VRP AP50 (`98.71%` INT8 / `98.69%` FP32), recall (`98.23%` / `98.34%`), and small-plate AP50–95 (`54.88%` / `55.76%`); `127.9 ms` (`144.0 MiB` RSS) for INT8, `54–58` FP at `0.05`. |
| Tightest CPU latency on varied vehicles | `vrp-256-int8.onnx` or `vrp-320-int8.onnx` | `vrp-256-int8`: lowest mean latency (`31.2 ms`, `91.9 MiB` RSS, `96.35%` VRP AP50). `vrp-320-int8`: `37.2 ms` (`94.6 MiB` RSS), `97.04%` VRP AP50, `94.95%` F1. |
| CMU-domain framing, tight boxes, or default API compatibility | `plate-320-int8.onnx` *(default)* or `plate-256-int8.onnx` | `plate-320-int8`: `99.93%` AP50, `79.46%` AP50–95, `51/52` (`0` FP) on CMU valid; `42.8 ms` mean (`94.7 MiB` RSS); `0.031` natural FPPI. Both CMU exports score `< 3%` AP50–95 on VRP small plates. |
| Precision (`int8` vs `fp32`) | `int8` for CPU; `fp32` as reference | Static QDQ INT8 cuts size from `11.54–11.67 MiB` to `3.15–3.29 MiB` and reduces shared CMU-52 mean latency `1.2×–2.3×`, within `0.85` pp AP50–95 on CMU valid and `0.39` pp on VRP test. |

## Quickstart

### Download a single export from Hugging Face

Hugging Face stores all six FP32 exports (`models/*-fp32.onnx`, each `> 10 MiB`) via Git LFS/Xet:

```python
from huggingface_hub import hf_hub_download

model_path = hf_hub_download(
    repo_id="imsobluu/thai-plate-detector",
    filename="models/vrp-480-int8.onnx",  # default CLI/API model: "models/plate-320-int8.onnx"
)
```

### Run CLI or Python inference locally

Requires Python 3.12 with [`requirements.txt`](https://github.com/imsobluu/thai-plate-detector/blob/main/requirements.txt) (`numpy==2.5.5`, `onnxruntime==1.31.1`, `Pillow==13.0.0`):

```sh
git clone https://github.com/imsobluu/thai-plate-detector.git
cd thai-plate-detector
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sha256sum -c SHA256SUMS        # macOS: shasum -a 256 -c SHA256SUMS
python -m unittest discover -s tests -t . -q

# Default CMU export (320 INT8)
python detect.py photo.jpg --size 320 --precision int8 --threshold 0.05

# VRP export (480 INT8)
python detect.py photo.jpg --family vrp --size 480 --precision int8 --threshold 0.05
```

| CLI flag | Default | Valid values |
|---|---|---|
| `--family` | `cmu` | `cmu`, `vrp` |
| `--size` | `320` | `256`, `320` for both families; `480`, `640` for `vrp` |
| `--precision` | `int8` | `int8`, `fp32` |
| `--threshold` | `0.05` | Float in `[0, 1]` (keeps detections with `score > threshold`) |

The CLI applies EXIF orientation (`ImageOps.exif_transpose`) and prints JSON with oriented `width`, `height`, and up to three `plates` (`score`, `xyxy` in oriented image pixels). From Python, reuse one `InferenceSession` and pass an already oriented `PIL.Image` (`max_detections` defaults to `3`, accepts `1..100`):

```python
from PIL import Image, ImageOps
from detect import detect, session

runtime = session(size=480, precision="int8", family="vrp")  # default: session(320, "int8", family="cmu")
with Image.open("photo.jpg") as src:
    plates = detect(
        runtime,
        ImageOps.exif_transpose(src),
        threshold=0.05,
        max_detections=3,
    )
```

> **Operating point notice:** The default `0.05` confidence threshold is an exploratory cutoff from `52` plate-positive CMU validation images and was not tuned per VRP resolution. Validate `--threshold` on target camera imagery, including plate-free scenes, prior to deployment.

## Intended uses and out-of-scope uses

- **Intended uses:** Local, CPU-only bounding-box localization of vehicle license plates in full-vehicle photographs for downstream OCR or redaction workflows, and reproducible CPU benchmarking of FP32 vs. static QDQ INT8 YOLOv8n exports.
- **Out-of-scope uses:** Plate character reading (OCR), unattended enforcement, ticketing, tolling, gate access control, vehicle tracking, safety-critical automotive control, pre-cropped/full-frame plate inputs (`0/709` recall on AU Parking v4 `half_or_more`), or unvalidated deployment on plate-free camera streams or low-light/motion-blur domains without domain evaluation and human oversight.

## Evaluation results

All evaluations share the same postprocessing pipeline (`NMS` at IoU `0.45` for YOLOv8n; no NMS for the RT-DETRv2 reference). Precision, recall, and F1 match the CLI defaults (`score > 0.05`, top `3` boxes, greedy one-to-one matching at IoU `≥ 0.50`). COCO single-class `mAP@50`, `mAP@75`, `mAP@50–95`, and `AR@100` rank up to `100` boxes per image with `score > 0` (except the historical six-model YOLOv9-T comparison in [`docs/BENCHMARKS.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/BENCHMARKS.md), which uses `score > 0.001` to match the YOLOv9-T score floor).

### RT-DETRv2 comparison on VRP test

On 882 images with 902 labeled plates, RT-DETRv2 and VRP 640 INT8 each missed 17 plates at a score cutoff of 0.20. They missed different plates. VRP 480 INT8 recorded two fewer false positives than RT-DETRv2 and six more misses.

<!-- BEGIN GENERATED: vrp-reference -->
| Detector | AP50 | AP50–95 | F1 (>0.20) | Mean (ms) | p95 (ms) | Peak RSS (MiB) | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| RT-DETRv2 FP32 | 98.56% | 71.10% | 97.95% | 4,832.5 | 8,155.9 | 447.8 | 1.0× |
| `vrp-256-int8` | 96.35% | 67.95% | 96.21% | 40.3 | 90.6 | 96.7 | 120.1× |
| `vrp-320-int8` | 97.04% | 68.86% | 97.16% | 36.0 | 74.5 | 99.6 | 134.3× |
| `vrp-480-int8` | 97.90% | 70.28% | 97.72% | 94.2 | 169.5 | 118.8 | 51.3× |
| `vrp-640-int8` | 98.71% | 70.66% | 97.68% | 177.1 | 328.5 | 147.8 | 27.3× |
<!-- END GENERATED: vrp-reference -->

Each worker had 0.5 vCPU and 512 MiB with no swap. Six RT-DETRv2 workers split the images. One worker per YOLOv8n model processed the full split. Speedup compares mean time per image, including JPEG decoding and postprocessing. Concurrent workers shared a host, so contention can affect the timing order. AP uses up to 100 ranked detections. F1 uses the top three at IoU ≥ 0.50.

[Detection counts at 0.05 and 0.20 and reproduction instructions](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/BENCHMARKS.md#rt-detrv2-comparison-on-vrp-test) · [Full results](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/vrp-reference.json)

<a id="vrp-models"></a>
### VRP test accuracy (in-domain held-out test)

Measured on the shipped ONNX files over the held-out VRP test split (`test.zip`, SHA-256 `8fbc65b333765e9883ba0a86a767c87875c6e1a420ff9eb6c411ed9e58155026`, **882 images, 902 labeled plates, 0 empty scenes**, country distribution unverified). Source reports: [`benchmarks/results/vrp-test.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/vrp-test.json) and [`benchmarks/results/vrp-curves.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/vrp-curves.json).

<!-- BEGIN GENERATED: vrp-test-hf -->
| Download | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/902) | Recall 95% CI | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [`vrp-256-int8`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-256-int8.onnx) | 96.35% | 81.31% | 67.95% | 71.86% | 91.17% | 96.12% (867/902) | 94.64%–97.28% | 84 | 93.58% |
| [`vrp-256-fp32`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-256-fp32.onnx) | 96.39% | 82.62% | 68.34% | 72.18% | 91.54% | 96.01% (866/902) | 94.52%–97.19% | 80 | 93.72% |
| [`vrp-320-int8`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-320-int8.onnx) | 97.04% | 80.97% | 68.86% | 72.69% | 93.08% | 96.90% (874/902) | 95.54%–97.93% | 65 | 94.95% |
| [`vrp-320-fp32`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-320-fp32.onnx) | 97.41% | 81.85% | 69.02% | 72.73% | 93.18% | 97.01% (875/902) | 95.67%–98.02% | 64 | 95.06% |
| [`vrp-480-int8`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-480-int8.onnx) | 97.90% | 85.82% | 70.28% | 73.94% | 96.93% | 97.89% (883/902) | 96.73%–98.73% | 28 | 97.41% |
| [`vrp-480-fp32`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-480-fp32.onnx) | 97.92% | 85.78% | 70.54% | 74.29% | 96.82% | 97.78% (882/902) | 96.60%–98.64% | 29 | 97.30% |
| [`vrp-640-int8`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-640-int8.onnx) | 98.71% | 85.13% | 70.66% | 74.66% | 94.26% | 98.23% (886/902) | 97.14%–98.98% | 54 | 96.20% |
| [`vrp-640-fp32`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-640-fp32.onnx) | 98.69% | 85.92% | 70.84% | 74.76% | 93.86% | 98.34% (887/902) | 97.27%–99.07% | 58 | 96.05% |
<!-- END GENERATED: vrp-test-hf -->

Exact two-sided 95% Clopper-Pearson binomial intervals assume independent trials; multi-plate scenes and retained near-duplicates (`14` earlier-match images at `32 × 32` correlation `≥ 0.95` in [`benchmarks/results/audit.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/audit.json)) can make these intervals optimistic.

![VRP precision-recall curves across all eight VRP exports](https://raw.githubusercontent.com/imsobluu/thai-plate-detector/main/docs/vrp-pr.svg)

#### Detection accuracy by plate size on VRP (`AP50–95`)

COCO `AP50–95` stratified by annotated box area in source image pixels (`Small`: `< 1,024 px²`; `Medium`: `1,024–9,215 px²`; `Large`: `≥ 9,216 px²`). CMU v1 contains `0` COCO-small plates across all splits, and all four CMU exports score `< 3%` AP50–95 on VRP small plates (CMU zero-shot from [`benchmarks/results/external.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/external.json); VRP in-domain from [`benchmarks/results/vrp-test.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/vrp-test.json)):

<!-- BEGIN GENERATED: vrp-by-size -->
| Export | VRP evaluation status | Small (`151`) | Medium (`707`) | Large (`44`) |
|---|---|---:|---:|---:|
| `plate-320-int8` | Zero-shot | 2.35% | 40.39% | 24.58% |
| `plate-320-fp32` | Zero-shot | 1.82% | 39.61% | 25.19% |
| `plate-256-int8` | Zero-shot | 2.68% | 42.51% | 22.18% |
| `plate-256-fp32` | Zero-shot | 2.33% | 43.26% | 21.35% |
| `vrp-256-int8` | In-domain test | 47.84% | 71.51% | 71.68% |
| `vrp-256-fp32` | In-domain test | 48.24% | 71.98% | 72.23% |
| `vrp-320-int8` | In-domain test | 49.17% | 72.48% | 73.61% |
| `vrp-320-fp32` | In-domain test | 49.41% | 72.37% | 73.90% |
| `vrp-480-int8` | In-domain test | 53.50% | 73.30% | 73.44% |
| `vrp-480-fp32` | In-domain test | 54.43% | 73.28% | 73.64% |
| `vrp-640-int8` | In-domain test | 54.88% | 73.65% | 72.63% |
| `vrp-640-fp32` | In-domain test | 55.76% | 73.61% | 71.92% |
<!-- END GENERATED: vrp-by-size -->

### CMU Thailand License Plates v1 (in-domain)

Each CMU v1 validation (`52` images, `52` plates) and test (`7` images, `7` plates) image is a `640 × 640` square containing one labeled plate and no empty scenes (`7/7` test recall corresponds to a 95% Clopper-Pearson CI of `59.04%–100.00%`). Source report: [`benchmarks/results/accuracy.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/accuracy.json).

<!-- BEGIN GENERATED: cmu-accuracy -->
| Split | Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/N) | Recall 95% CI | FP | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Validation (`N = 52`) | `plate-320-int8` | 99.93% | 92.89% | 79.46% | 82.31% | 100.00% | 98.08% (51/52) | 89.74%–99.95% | 0 | 99.03% |
| Validation (`N = 52`) | `plate-320-fp32` | 99.93% | 95.47% | 79.61% | 82.88% | 100.00% | 96.15% (50/52) | 86.79%–99.53% | 0 | 98.04% |
| Validation (`N = 52`) | `plate-256-int8` | 99.59% | 97.38% | 77.43% | 82.12% | 96.23% | 98.08% (51/52) | 89.74%–99.95% | 2 | 97.14% |
| Validation (`N = 52`) | `plate-256-fp32` | 99.47% | 97.27% | 78.28% | 82.69% | 96.23% | 98.08% (51/52) | 89.74%–99.95% | 2 | 97.14% |
| Test (`N = 7`) | `plate-320-int8` | 100.00% | 100.00% | 75.95% | 80.00% | 100.00% | 100.00% (7/7) | 59.04%–100.00% | 0 | 100.00% |
| Test (`N = 7`) | `plate-320-fp32` | 100.00% | 100.00% | 78.10% | 80.00% | 100.00% | 100.00% (7/7) | 59.04%–100.00% | 0 | 100.00% |
| Test (`N = 7`) | `plate-256-int8` | 100.00% | 100.00% | 80.00% | 80.00% | 100.00% | 100.00% (7/7) | 59.04%–100.00% | 0 | 100.00% |
| Test (`N = 7`) | `plate-256-fp32` | 100.00% | 100.00% | 79.03% | 80.00% | 100.00% | 100.00% (7/7) | 59.04%–100.00% | 0 | 100.00% |
<!-- END GENERATED: cmu-accuracy -->

### External zero-shot, timing, and baseline references

Complete tables and protocols are maintained in the repository benchmark reports (all tables generated from committed JSON):

- **Shared CMU-52 timing & RT-DETRv2 FP32 ([`docs/REFERENCE.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/REFERENCE.md), [`benchmarks/results/reference.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/reference.json)):** Under identical `0.5 vCPU` / `512 MiB` containers, external `RT-DETRv2 FP32` (`640`) reached `100.00%` AP50, `66.05%` AP50–95, and `52/52` recall (`10` FP) at `4,157.2 ms` mean and `440.5 MiB` peak RSS (`32×–133×` slower than the INT8 YOLOv8n exports). All eight VRP exports reached `52/52` (`100.00%`) transfer recall with `72.22%–82.54%` precision (`11–20` extra boxes) and `48.95%–57.68%` AP50–95.
- **External AU Parking v4 & overlap audit ([`docs/BENCHMARKS.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/BENCHMARKS.md), [`benchmarks/results/external.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/external.json), [`benchmarks/results/audit.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/audit.json)):** Zero-shot CMU exports scored `11.42%–11.59%` `mAP@50` on the full AU Parking v4 test split (`816` images, `840` labels, `657` full-frame boxes): `0/709` (`0.00%`) on `half_or_more` and `67.94%–69.47%` recall on exploratory `under_half` (`66.13%–67.74%` after excluding the `7` CMU-matching test stems in [`benchmarks/historical/sensitivity.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/historical/sensitivity.json)). Do not pool CMU and AU test sets.
- **Threshold sweep, negative scenes, and historical YOLOv9-T baselines ([`docs/BENCHMARKS.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/BENCHMARKS.md#negative-scenes)):** On `97` visually screened COCO128 plate-free scenes at `score > 0.05`, CMU exports recorded `0.010–0.031` natural FPPI (`1–3/97` images affected) vs. `0.557–0.567` for Open Image Models YOLOv9-T (`256`, `384`); negative-scene FPPI has not yet been measured for the eight VRP exports. Complete CMU validation threshold sweeps ([`benchmarks/historical/results.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/historical/results.json)) and two-pass YOLOv9-T comparisons ([`benchmarks/historical/comparison.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/historical/comparison.json), [`benchmarks/historical/transfer.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/historical/transfer.json)) are in [`docs/BENCHMARKS.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/BENCHMARKS.md).

## Limitations, failure modes, and ethical considerations

1. **Failure on pre-cropped or full-frame plates (`≥ 50%` width):** Across `708` images (`709` plates, `657` full-frame boxes) in AU Parking v4 `half_or_more`, all four CMU exports recorded `0/709` recall (`0.00%`, 95% CI `0.00%–0.52%`) and `38–55` false positives. The detectors expect vehicle/scene context around the plate.
2. **Small plates and domain shift (CMU family):** CMU v1 contains `0` COCO-small plates and `141` training images. Zero-shot CMU recall dropped from `98.08%` on CMU valid to `54.88%–57.98%` on VRP (`1.82%–2.68%` small-plate AP50–95) and `67.94%–69.47%` on AU `under_half`.
3. **VRP coverage and unmeasured negative FPPI:** Country distribution in VRP v1 is unverified, VRP test contains `0` empty scenes, and negative-scene FPPI has not yet been measured for the eight VRP exports.
4. **Exploratory `0.05` threshold and cross-model calibration:** None of CMU v1, VRP, or AU Parking v4 includes empty plate-free scenes. Confidence calibration differs across model families and architectures; validate `--threshold` on target scenes including negatives.
5. **Calibration aspect ratio difference:** CMU INT8 calibration used `141` `640 × 640` squares without padding, whereas VRP INT8 calibration used `160` letterboxed training images. Validate non-square aspect ratios on target cameras.
6. **Top-3 CLI cap and EXIF boundary:** `detect.py` CLI returns at most `3` boxes (`max_detections` `1..100` in Python) and applies `ImageOps.exif_transpose`; Python callers must pass pre-oriented images.
7. **Privacy and ethics:** Vehicle photos and license plates can identify individuals and may be regulated as personal data (e.g., Thailand's PDPA, GDPR). Inference runs locally without transmitting images; operators remain responsible for lawful collection, data minimization, access control, and human oversight in consequential workflows.

## Training details and reproducibility

All six checkpoints were fine-tuned from COCO-pretrained [`yolov8n.pt`](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt) (SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`) on CUDA using [`training/requirements.txt`](https://github.com/imsobluu/thai-plate-detector/blob/main/training/requirements.txt) (PyTorch `2.14.1`, inference deps, Ultralytics `8.4.165`, PyYAML, ONNX `1.23.2`), with third-party trackers disabled:

- **CMU family ([`training/train.py`](https://github.com/imsobluu/thai-plate-detector/blob/main/training/train.py)):** Trains `15` epochs (`AdamW`, `lr0=0.001`, batch `16`, `seed=17`, `amp=False`, no flips/mosaic; epoch logs in [`training/320.csv`](https://github.com/imsobluu/thai-plate-detector/blob/main/training/320.csv) and [`training/256.csv`](https://github.com/imsobluu/thai-plate-detector/blob/main/training/256.csv)), exports opset-17 FP32 ONNX, and runs static MinMax QDQ INT8 quantization (`63/64` `Conv` nodes quantized, `/model.22/dfl/conv/Conv` FP32) calibrated on `141` training images.
- **VRP family ([`training/train_vrp.py`](https://github.com/imsobluu/thai-plate-detector/blob/main/training/train_vrp.py), [`training/quantize_vrp.py`](https://github.com/imsobluu/thai-plate-detector/blob/main/training/quantize_vrp.py)):** Prepares deduplicated splits (`1,765` valid, `6,176` train; `test` excluded), trains `15` epochs at `256`/`320`/`480`/`640` (`AdamW`, `lr0=0.001`, batch `64`, `seed=17`, mixed precision, no flips/mosaic), exports opset-17 FP32 ONNX, and applies CPU static MinMax QDQ INT8 quantization calibrated on `160` letterboxed training images (`seed=17`).

```sh
# Verify weights, unit tests, static complexity, and docs consistency
sha256sum -c SHA256SUMS        # macOS: shasum -a 256 -c SHA256SUMS
python -m unittest discover -s tests -t . -q
python training/complexity.py --check benchmarks/results/complexity.json
python training/complexity.py --family vrp --check benchmarks/results/vrp-complexity.json
python scripts/generate_docs.py --check
python scripts/validate_docs.py --require-hf --check-checksums

# Reproduce evaluations (keep dataset archives outside checkout; requires pycocotools==2.0.11)
python -m evaluation accuracy /path/to/cmu.zip
python -m evaluation vrp-eval /path/to/vrp-test.zip
python -m evaluation vrp-curves /path/to/vrp-test.zip --output runs/vrp-curves.json
```

Known package versions and byte-level packaging records are stored in [`benchmarks/results/environment.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/environment.json), [`benchmarks/results/packaging.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/packaging.json), and [`benchmarks/results/vrp-packaging.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results/vrp-packaging.json) (original GPU model, CUDA driver, and full lockfile were not recorded).

## License, attribution, and citation

- **License:** [GNU AGPL v3](https://github.com/imsobluu/thai-plate-detector/blob/main/LICENSE). Derived from [Ultralytics YOLOv8n](https://github.com/ultralytics/ultralytics) via fine-tuning, ONNX export, and static quantization; see [Ultralytics licensing](https://www.ultralytics.com/license).
- **Training and in-domain evaluation datasets:**
  - **CMU family:** CMU, [Thailand License Plates v1](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (polygon annotations converted to enclosing rectangles; source images excluded).
  - **VRP family:** Augmented Startups, [Vehicle Registration Plates v1](https://universe.roboflow.com/augmented-startups/vehicle-registration-plates-trudk/dataset/1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), via [`keremberke/license-plate-object-detection` (`data/` at `a51194c7`)](https://huggingface.co/datasets/keremberke/license-plate-object-detection/tree/a51194c739991abb50ac8afe14704aa99a66cf51/data).
- **External zero-shot evaluation datasets and baselines:**
  - AU Parking, [AU Parking v4 (`license-plate-eql7j`)](https://universe.roboflow.com/au-parking-ffplf/license-plate-eql7j), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), via verified mirror [`llsrwsaint225/Thai-License-Plate-Dataset` (`test/` at `537587b2`)](https://github.com/llsrwsaint225/Thai-License-Plate-Dataset/tree/537587b2dbb1b622c5b0da373d4651d64e6b5f4c/test).
  - [Ultralytics COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) (`97` selected negative control scenes without visible plates).
  - External references: [`justjuu/rtdetr-v2-license-plate-detection`](https://huggingface.co/justjuu/rtdetr-v2-license-plate-detection/tree/0ca7598f58649fe4a27db22ad72dca7be70314b1) and [Open Image Models](https://github.com/ankandrew/open-image-models) YOLOv9-T plate detectors.

### Citation

```bibtex
@misc{imsobluu2026thaiplatedetector,
  author       = {imsobluu},
  title        = {Thai Plate Detector: Lightweight YOLOv8n ONNX Models for CPU License Plate Detection},
  year         = {2026},
  howpublished = {\url{https://github.com/imsobluu/thai-plate-detector}},
  note         = {ONNX weights mirrored at \url{https://huggingface.co/imsobluu/thai-plate-detector}}
}
```

When reporting results from derived work, also credit Ultralytics YOLOv8 and the relevant CC BY 4.0 dataset authors listed above.

---

[GitHub repository](https://github.com/imsobluu/thai-plate-detector) · [Developer README](https://github.com/imsobluu/thai-plate-detector/blob/main/README.md) · [Shared timing & RT-DETR](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/REFERENCE.md) · [Benchmarks](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/BENCHMARKS.md) · [Architecture](https://github.com/imsobluu/thai-plate-detector/blob/main/ARCHITECTURE.md) · [Agent guide](https://github.com/imsobluu/thai-plate-detector/blob/main/AGENTS.md) · [Contributing](https://github.com/imsobluu/thai-plate-detector/blob/main/CONTRIBUTING.md)
