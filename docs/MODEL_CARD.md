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
      name: benchmarks/accuracy.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/accuracy.json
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
      name: benchmarks/accuracy.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/accuracy.json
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
      name: benchmarks/external.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/external.json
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
      name: benchmarks/external.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/external.json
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
      name: benchmarks/accuracy.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/accuracy.json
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
      name: benchmarks/accuracy.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/accuracy.json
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
      name: benchmarks/external.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/external.json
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
      name: benchmarks/external.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/external.json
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
      name: benchmarks/accuracy.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/accuracy.json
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
      name: benchmarks/accuracy.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/accuracy.json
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
      name: benchmarks/external.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/external.json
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
      name: benchmarks/external.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/external.json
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
      name: benchmarks/accuracy.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/accuracy.json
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
      name: benchmarks/accuracy.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/accuracy.json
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
      name: benchmarks/external.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/external.json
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
      name: benchmarks/external.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/external.json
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
      name: benchmarks/vrp-test.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/vrp-test.json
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
      name: benchmarks/reference.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/reference.json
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
      name: benchmarks/vrp-test.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/vrp-test.json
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
      name: benchmarks/reference.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/reference.json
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
      name: benchmarks/vrp-test.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/vrp-test.json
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
      name: benchmarks/reference.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/reference.json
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
      name: benchmarks/vrp-test.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/vrp-test.json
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
      name: benchmarks/reference.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/reference.json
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
      name: benchmarks/vrp-test.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/vrp-test.json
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
      name: benchmarks/reference.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/reference.json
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
      name: benchmarks/vrp-test.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/vrp-test.json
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
      name: benchmarks/reference.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/reference.json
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
      name: benchmarks/vrp-test.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/vrp-test.json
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
      name: benchmarks/reference.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/reference.json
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
      name: benchmarks/vrp-test.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/vrp-test.json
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
      name: benchmarks/reference.json
      url: https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/reference.json
---

# Thai plate detector

The Thai plate detector is a single-class [YOLOv8n](https://github.com/ultralytics/ultralytics) model for license plate localization. Each detection consists of a bounding box and a confidence score for the class `plate` (ID 0). Character recognition requires a separate OCR model.

Six checkpoints were fine-tuned from COCO-pretrained `yolov8n.pt`. Two use [CMU Thailand License Plates v1](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl) at input resolutions of 256 × 256 and 320 × 320. Four use [Vehicle Registration Plates v1](https://universe.roboflow.com/augmented-startups/vehicle-registration-plates-trudk/dataset/1) at 256 × 256, 320 × 320, 480 × 480 and 640 × 640.

Each checkpoint has two ONNX exports (opset 17), FP32 and statically quantized INT8. All 12 exports have 3,005,827 learned parameters after batch normalization fusion. The Python API and CLI use single-threaded ONNX Runtime on CPU and default to `plate-320-int8.onnx`.

> **Source:** This document is maintained at [`docs/MODEL_CARD.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/MODEL_CARD.md) in the [GitHub repository](https://github.com/imsobluu/thai-plate-detector) and published verbatim as the Hugging Face model card on [`imsobluu/thai-plate-detector`](https://huggingface.co/imsobluu/thai-plate-detector).

## Model details

| Property | Value |
|---|---|
| **Task** | Single-class object detection (`plate`, label ID `0`) |
| **Base architecture** | [Ultralytics YOLOv8n](https://github.com/ultralytics/ultralytics) (`yolov8n.pt`, COCO pretrained; `3,005,827` fused learned parameters) |
| **Trained checkpoints / exports** | `6` fine-tuned checkpoints (`2` CMU + `4` VRP) exported as `12` ONNX artifacts (`6` FP32 + `6` static QDQ INT8) |
| **CMU variants** | [`plate-320-int8.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/plate-320-int8.onnx) *(default)*, [`plate-320-fp32.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/plate-320-fp32.onnx), [`plate-256-int8.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/plate-256-int8.onnx), [`plate-256-fp32.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/plate-256-fp32.onnx) |
| **VRP variants** | [`vrp-256-int8.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-256-int8.onnx), [`vrp-256-fp32.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-256-fp32.onnx), [`vrp-320-int8.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-320-int8.onnx), [`vrp-320-fp32.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-320-fp32.onnx), [`vrp-480-int8.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-480-int8.onnx), [`vrp-480-fp32.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-480-fp32.onnx), [`vrp-640-int8.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-640-int8.onnx), [`vrp-640-fp32.onnx`](https://huggingface.co/imsobluu/thai-plate-detector/resolve/main/models/vrp-640-fp32.onnx) |
| **Export format** | ONNX opset 17; static MinMax QDQ INT8 (`QInt8` activations, symmetric per-channel `QInt8` weights on `63/64` `Conv` nodes; `/model.22/dfl/conv/Conv` kept in FP32) and FP32 |
| **Input tensor** | `images`: `float32` NCHW `[1, 3, S, S]` (`S ∈ {256, 320, 480, 640}`), RGB, bilinear aspect-preserving resize centered on `(114, 114, 114)` padding, scaled by `1 / 255` |
| **Output tensor** | `output0`: `float32` `[1, 5, N]` (`N = 1344` at `256`, `2100` at `320`, `4725` at `480`, `8400` at `640`), channels `[cx, cy, w, h, score]` in input-tensor pixels |
| **Inference runtime** | ONNX Runtime CPU (`onnxruntime==1.31.1`, `CPUExecutionProvider`, `1` intra/inter thread, `ORT_SEQUENTIAL`, spinning disabled) |
| **CMU training & calibration data** | [CMU Thailand License Plates v1](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); `141` training images / `142` boxes used for training and INT8 calibration; `52` validation; `7` test held out) |
| **VRP training & calibration data** | [Vehicle Registration Plates v1](https://universe.roboflow.com/augmented-startups/vehicle-registration-plates-trudk/dataset/1) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) via [`keremberke/license-plate-object-detection`](https://huggingface.co/datasets/keremberke/license-plate-object-detection/tree/a51194c739991abb50ac8afe14704aa99a66cf51/data) (`6,176` deduplicated training images; `1,765` validation; `882` test held out; `160` letterboxed training images used for INT8 calibration) |
| **Integrity manifest** | [`SHA256SUMS`](https://github.com/imsobluu/thai-plate-detector/blob/main/SHA256SUMS) (verified by [`detect.py`](https://github.com/imsobluu/thai-plate-detector/blob/main/detect.py) before loading) |
| **License** | [GNU AGPL v3](https://github.com/imsobluu/thai-plate-detector/blob/main/LICENSE) |
| **Repositories** | [GitHub (`imsobluu/thai-plate-detector`)](https://github.com/imsobluu/thai-plate-detector) · [Hugging Face (`imsobluu/thai-plate-detector`)](https://huggingface.co/imsobluu/thai-plate-detector) |

## Model variants and tradeoff summary

![Overview of all twelve ONNX exports on public VRP test accuracy and model footprint](https://raw.githubusercontent.com/imsobluu/thai-plate-detector/main/docs/overview.svg)

### Unified comparison of all 12 exports

Every row reports measured properties of the shipped ONNX file. Shared latency and peak RSS come exclusively from the 52-image CMU v1 validation container benchmark ([`benchmarks/reference.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/reference.json), [`docs/REFERENCE.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/REFERENCE.md)), run under identical limits (`0.5 vCPU`, `512 MiB` RAM, no swap, one ORT CPU thread, two warmups, one serial pass from JPEG decode through top-3 postprocessing). VRP test accuracy (`882` images, `902` plates) comes from [`benchmarks/external.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/external.json) for CMU exports (zero-shot) and [`benchmarks/vrp-test.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/vrp-test.json) for VRP exports (in-domain test). CMU validation accuracy (`52` images, `52` plates) comes from [`benchmarks/reference.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/reference.json) (matching [`benchmarks/accuracy.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/accuracy.json) for CMU exports).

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

- **Parameters and nominal compute:** All twelve exports contain **3,005,827 fused learned parameters** (`3,000,432` Conv weights and `5,395` Conv biases across `63` learned `Conv` nodes; excludes the fixed 16-element FP32 DFL projection `/model.22/dfl/conv/Conv`, QDQ scales/zero-points, and graph constants). Nominal Conv-only compute at batch 1 (`1 MAC = 2 FLOPs`, decimal `1e9` scaling): `256` uses `0.647 GMAC` (`1.293 GFLOPs`), `320` uses `1.010 GMAC` (`2.021 GFLOPs`), `480` uses `2.273 GMAC` (`4.547 GFLOPs`), and `640` uses `4.041 GMAC` (`8.083 GFLOPs`). INT8 quantization reduces file size by ~`3.6×` and changes arithmetic precision without changing nominal Conv op counts. Static graph analyses are recorded in [`benchmarks/complexity.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/complexity.json) (CMU) and [`benchmarks/vrp-complexity.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/vrp-complexity.json) (VRP).
- **Training-split overlap by family:** CMU validation (`52` images) is **in-domain** for the four CMU exports (and informed CMU checkpoint selection and threshold analysis) and a **transfer evaluation** for the eight VRP exports and RT-DETRv2. Conversely, VRP test (`882` images, `902` plates) is an **in-domain held-out test split** for the eight VRP exports (excluded from VRP training and calibration) and a **zero-shot external evaluation** for the four CMU exports. Accuracy differences across families reflect dataset domain and training size (`6,176` vs `141` images) as well as resolution.
- **Shared timing protocol vs. separate two-pass baseline timing:** The latency and RSS columns above reflect the single-pass 52-image CMU validation protocol in [`docs/REFERENCE.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/REFERENCE.md) (JPEG decode through postprocessing; with `52` samples per model, p95 is sensitive to CPU quota throttling). Separate two-pass container timings comparing the four CMU exports against the Open Image Models YOLOv9-T baselines (`118` pooled CMU samples, including ZIP read) are reported under [Latency, memory, and resource footprint](#latency-memory-and-resource-footprint) and [`docs/BENCHMARKS.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/BENCHMARKS.md).

### Selection summary by operating constraint

| Deployment constraint | Primary candidate | Measured evidence |
|---|---|---|
| Balanced accuracy, precision, and CPU latency on varied vehicle imagery | `vrp-480-int8.onnx` | Highest VRP test F1 (`97.41%`; `96.93%` precision, `97.89%` recall, `28` FP—lowest false-positive count among VRP exports at `> 0.05`), `97.90%` AP50, `70.28%` AP50–95, `53.50%` small-plate AP50–95; `99.31%` AP50 and `100.00%` recall (`52/52`) on CMU validation transfer; `3.22 MiB`, `4.547` Conv GFLOPs, `77.8 ms` mean / `99.1 ms` p95, `112.8 MiB` RSS on shared CMU-52 timing. |
| Maximum recall and small-plate localization with higher CPU and memory budget | `vrp-640-int8.onnx` (or `vrp-640-fp32.onnx`) | Highest VRP AP50 (`98.71%` INT8 / `98.69%` FP32), AP50–95 (`70.66%` / `70.84%`), recall (`98.23%` / `98.34%`, `886–887/902`), and small-plate AP50–95 (`54.88%` / `55.76%`), at `8.083` Conv GFLOPs and `127.9 ms` (`144.0 MiB` RSS) for INT8 or `259.9 ms` (`148.0 MiB` RSS) for FP32 on shared CMU-52 timing; emits `54–58` FP on VRP test at `0.05`. |
| Strictest CPU latency budget on broader vehicle imagery | `vrp-256-int8.onnx` or `vrp-320-int8.onnx` | `vrp-256-int8`: lowest shared CMU-52 mean latency (`31.2 ms` mean / `65.0 ms` p95, `91.9 MiB` RSS, `1.293` GFLOPs) with `96.35%` VRP AP50, `67.95%` AP50–95, and `93.58%` F1 (`84` FP). `vrp-320-int8`: `37.2 ms` mean / `74.5 ms` p95 (`94.6 MiB` RSS, `2.021` GFLOPs), `97.04%` VRP AP50, `68.86%` AP50–95, `94.95%` F1 (`65` FP), and `100.00%` CMU validation AP50. |
| CMU-domain Thai vehicle framing, tight bounding boxes, or default API compatibility | `plate-320-int8.onnx` *(default)* or `plate-256-int8.onnx` | `plate-320-int8`: `99.93%` AP50, `79.46%` AP50–95, `51/52` matches (`0` FP) on CMU validation; `42.8 ms` mean / `83.4 ms` p95 (`94.7 MiB` RSS) on shared CMU-52 timing; `0.031` natural background FPPI (`3/97`). `plate-256-int8`: `3.15 MiB`, `1.293` GFLOPs, `99.59%` AP50, `77.43%` AP50–95, `51/52` (`2` FP) on CMU validation. Both CMU exports score `< 3%` AP50–95 on VRP small plates. |
| Precision choice (`int8` vs `fp32`) | `int8` for CPU deployment; `fp32` as unquantized reference | Static QDQ INT8 reduces model size from `11.54–11.67 MiB` to `3.15–3.29 MiB` and reduces shared CMU-52 mean latency by `1.2×–2.3×` across all six checkpoints, while remaining within `0.85` pp AP50–95 on CMU validation and `0.39` pp AP50–95 on VRP test. |
| External baselines (`RT-DETRv2`, `YOLOv9-T`) | Evaluated in [`docs/REFERENCE.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/REFERENCE.md) and [`docs/BENCHMARKS.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/BENCHMARKS.md) | On shared CMU-52 timing, `RT-DETRv2 FP32` (`640`) reached `100.00%` AP50 and `66.05%` AP50–95 (`52/52` recall, `10` FP) at `4,157.2 ms` mean and `440.5 MiB` peak RSS (`32×–133×` slower than the INT8 YOLOv8n exports). Against Open Image Models `YOLOv9-T 384`, CMU exports had lower CMU latency (`44.3` vs `153.6 ms` two-pass) and lower natural background FPPI (`0.031` vs `0.567`), whereas on VRP test `YOLOv9-T 384` (`96.24%` AP50, `56.40%` AP50–95) outperformed zero-shot CMU exports and scored below all eight in-domain VRP exports (`96.35%–98.71%` AP50, `67.95%–70.84%` AP50–95); baseline training overlap is unknown. |

## Quickstart

### Download weights from Hugging Face

Fetch a single ONNX artifact via `huggingface_hub` (Hugging Face stores all six FP32 exports, `models/*-fp32.onnx`, each `> 10 MiB`, via Git LFS/Xet):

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
python -m unittest -q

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

The CLI applies EXIF orientation (`ImageOps.exif_transpose`) and prints JSON with oriented `width`, `height`, and up to three `plates`, each containing `score` and `xyxy` (`[left, top, right, bottom]` in oriented image pixels):

```json
{"width": 1280, "height": 720, "plates": [{"score": 0.87, "xyxy": [410.2, 318.5, 592.4, 396.1]}]}
```

From Python, reuse one `InferenceSession` across images and pass an already oriented `PIL.Image` (`detect()` does not apply EXIF transposition; `max_detections` defaults to `3` and accepts integers `1..100`):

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

> **Operating point notice:** The default `0.05` confidence threshold is an exploratory cutoff derived from `52` plate-positive CMU validation images and was not independently tuned per VRP resolution. Validate `--threshold` on target imagery, including plate-free scenes, prior to deployment.

## Intended uses and out-of-scope uses

### Intended uses

- Local, CPU-only bounding-box localization of vehicle license plates in full-vehicle photographs.
- Cropping candidate plate regions for a separate downstream OCR model or privacy-preserving blurring/redaction workflow on CPU- and memory-constrained hosts.
- Reproducible baseline benchmarking of compact FP32 and static MinMax QDQ INT8 YOLOv8n exports on CPU.

### Out-of-scope uses

- **Plate character reading (OCR):** These exports output bounding boxes and confidence scores only; they do not transcribe text, provinces, or plate categories.
- **Unattended enforcement or consequential automation:** Do not deploy for automated ticketing, tolling, gate access control, law enforcement, or vehicle tracking without domain-specific validation, error monitoring, and human review.
- **Pre-cropped or full-frame plate inputs:** Empirically, all four CMU exports recorded `0/709` recall (`0.00%`) on the AU Parking v4 `half_or_more` slice where plates occupied `≥ 50%` of frame width (including `657` full-frame boxes).
- **Unvalidated domain shifts or empty-scene streams:** Negative-scene evidence is limited to small convenience controls on the CMU exports and has not yet been measured for VRP exports; there is no dedicated validation for nighttime/low-light CCTV, heavy rain/motion blur, or dense multi-vehicle frames exceeding three plates (unless `max_detections` is raised in Python and validated).
- **Safety-critical or real-time automotive control systems.**

## Evaluation results

All evaluations share the same postprocessing pipeline (`NMS` at IoU `0.45` for all YOLOv8n exports; no NMS for the RT-DETRv2 reference). Precision, recall, and F1 match the CLI defaults (`score > 0.05`, top `3` boxes, greedy one-to-one matching at IoU `≥ 0.50`). COCO single-class `mAP@50`, `mAP@75`, `mAP@50–95`, and `AR@100` rank up to `100` boxes per image with `score > 0` (except the six-model YOLOv9-T comparison in [`docs/BENCHMARKS.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/BENCHMARKS.md), which uses `score > 0.001` to match the YOLOv9-T score floor).

### Shared CMU validation and RT-DETR comparison

All twelve YOLOv8n exports and one portable FP32 ORT conversion of [`justjuu/rtdetr-v2-license-plate-detection`](https://huggingface.co/justjuu/rtdetr-v2-license-plate-detection/tree/0ca7598f58649fe4a27db22ad72dca7be70314b1) (`640 × 640` input) were evaluated under the same container protocol on the `52` CMU v1 validation images (`0.5 vCPU`, `512 MiB` RAM, no swap, one ORT CPU thread, two warmups, one serial pass). For the CMU family this split is in-domain; for the VRP family and RT-DETRv2 it is a transfer evaluation. Full protocol, artifact digests, and reproduction commands are in [`docs/REFERENCE.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/REFERENCE.md) and [`benchmarks/reference.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/reference.json).

![Mean and p95 latency across all twelve YOLOv8n exports and RT-DETRv2 FP32 on CMU validation](https://raw.githubusercontent.com/imsobluu/thai-plate-detector/main/docs/reference.svg)

| Model | Input | Split status | Precision | Recall (TP/52) | AP50 | AP50–95 | Mean (ms) | p95 (ms) | Peak RSS (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `RT-DETRv2 FP32` *(external)* | 640 | Transfer | 83.87% | 100.00% (52/52) | 100.00% | 66.05% | 4157.2 | 5686.1 | 440.5 |
| `plate-320-int8` *(default)* | 320 | In-domain | 100.00% | 98.08% (51/52) | 99.93% | 79.46% | 42.8 | 83.4 | 94.7 |
| `plate-320-fp32` | 320 | In-domain | 100.00% | 96.15% (50/52) | 99.93% | 79.61% | 82.5 | 100.9 | 107.9 |
| `plate-256-int8` | 256 | In-domain | 96.23% | 98.08% (51/52) | 99.59% | 77.43% | 43.0 | 96.5 | 91.8 |
| `plate-256-fp32` | 256 | In-domain | 96.23% | 98.08% (51/52) | 99.47% | 78.28% | 53.1 | 87.8 | 102.8 |
| `vrp-256-int8` | 256 | Transfer | 81.25% | 100.00% (52/52) | 99.89% | 56.45% | 31.2 | 65.0 | 91.9 |
| `vrp-256-fp32` | 256 | Transfer | 82.54% | 100.00% (52/52) | 99.89% | 57.68% | 59.8 | 93.3 | 102.8 |
| `vrp-320-int8` | 320 | Transfer | 74.29% | 100.00% (52/52) | 100.00% | 54.66% | 37.2 | 74.5 | 94.6 |
| `vrp-320-fp32` | 320 | Transfer | 77.61% | 100.00% (52/52) | 100.00% | 54.31% | 73.9 | 101.7 | 108.1 |
| `vrp-480-int8` | 480 | Transfer | 80.00% | 100.00% (52/52) | 99.31% | 53.76% | 77.8 | 99.1 | 112.8 |
| `vrp-480-fp32` | 480 | Transfer | 80.00% | 100.00% (52/52) | 99.31% | 54.30% | 175.2 | 225.2 | 124.3 |
| `vrp-640-int8` | 640 | Transfer | 74.29% | 100.00% (52/52) | 99.21% | 48.95% | 127.9 | 183.2 | 144.0 |
| `vrp-640-fp32` | 640 | Transfer | 72.22% | 100.00% (52/52) | 98.90% | 50.15% | 259.9 | 306.6 | 148.0 |

<a id="vrp-models"></a>
### VRP models

The eight VRP exports (`vrp-{256,320,480,640}-{int8,fp32}.onnx`) were derived from four YOLOv8n checkpoints fine-tuned separately per input size on `6,176` deduplicated training images from [Vehicle Registration Plates v1](https://universe.roboflow.com/augmented-startups/vehicle-registration-plates-trudk/dataset/1) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), via [`keremberke/license-plate-object-detection`](https://huggingface.co/datasets/keremberke/license-plate-object-detection/tree/a51194c739991abb50ac8afe14704aa99a66cf51/data)) for 15 epochs on a Colab T4 GPU. Checkpoints were selected on `1,765` validation images, and static INT8 QDQ quantization was calibrated on `160` letterboxed training images (`seed=17`). Country distribution is unverified.

#### VRP test accuracy

Measured on the held-out VRP test split (`test.zip`, SHA-256 `8fbc65b333765e9883ba0a86a767c87875c6e1a420ff9eb6c411ed9e58155026`, **882 images, 902 labeled plates, 0 empty scenes**). Source report: [`benchmarks/vrp-test.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/vrp-test.json).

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

Exact two-sided 95% Clopper-Pearson binomial intervals assume independent trials; multi-plate scenes and retained near-duplicates (`14` earlier-match images at correlation `≥ 0.95` in [`benchmarks/audit.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/audit.json)) can make these intervals optimistic. Precision–recall curves and descriptive threshold sweeps are recorded in [`benchmarks/vrp-curves.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/vrp-curves.json) (generated by [`vrp_curves.py`](https://github.com/imsobluu/thai-plate-detector/blob/main/vrp_curves.py)).

![VRP precision-recall curves across all eight VRP exports](https://raw.githubusercontent.com/imsobluu/thai-plate-detector/main/docs/vrp-pr.svg)

### In-domain evaluation (CMU Thailand License Plates v1)

Each CMU v1 validation (`52` images, `52` plates) and test (`7` images, `7` plates) image is a `640 × 640` square containing one labeled plate and no empty scenes. Exact 95% Clopper-Pearson binomial confidence intervals are reported for recall (`7/7` on test spans `59.04%–100.00%`). Source report: [`benchmarks/accuracy.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/accuracy.json).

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

macOS and Linux ARM64 (`0.5 vCPU`, `512 MiB`) runs of [`accuracy.py`](https://github.com/imsobluu/thai-plate-detector/blob/main/accuracy.py) produced identical scores.

### Threshold sweep and uncertainty

The default `0.05` threshold was selected empirically from the CMU v1 validation cutoff sweep in [`benchmarks/results.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results.json) (recorded for `plate-320-int8` and `plate-256-int8`; FP32 threshold sweeps were not recorded in that file):

- On CMU v1 validation (`N = 52`), true-positive plate detections occur down to raw scores below `0.20`. Raising the cutoff from `0.05` to `0.20` lowers `plate-320-int8` recall from `51/52` (`98.08%`, 95% CI `89.74%–99.95%`) to `46/52` (`88.46%`, 95% CI `76.56%–95.65%`) with `0` extra boxes, and lowers `plate-256-int8` from `51/52` to `47/52` (`90.38%`, 95% CI `78.97%–96.80%`).
- For `plate-320-int8`, `0.04` and `0.05` form an empirical validation plateau yielding `51/52` matches and `0` extra boxes (`99.03%` F1). Lowering below `0.04` adds false positives (`2` extra at `0.03`; `3` extra at `0.025–0.02` when recovering `52/52`; `22` extra at `0.01`).
- For `plate-320-fp32`, `mAP@50` matches `plate-320-int8` (`99.93%`) while recall at `score > 0.05` is `50/52` (`96.15%`, 95% CI `86.79%–99.53%`), confirming that its two missed plates remain ranked above background with scores `≤ 0.05`.

| Threshold (`score >`) | 320 INT8 TP/52 | 320 INT8 FP | 320 INT8 P | 320 INT8 R (95% CI) | 320 INT8 F1 | 256 INT8 TP/52 | 256 INT8 FP | 256 INT8 P | 256 INT8 R (95% CI) | 256 INT8 F1 |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---:|
| 0.200 | 46/52 | 0 | 100.00% | 88.46% (76.56–95.65%) | 93.88% | 47/52 | 0 | 100.00% | 90.38% (78.97–96.80%) | 94.95% |
| 0.150 | 47/52 | 0 | 100.00% | 90.38% (78.97–96.80%) | 94.95% | 48/52 | 0 | 100.00% | 92.31% (81.46–97.86%) | 96.00% |
| 0.100 | 49/52 | 0 | 100.00% | 94.23% (84.05–98.79%) | 97.03% | 50/52 | 1 | 98.04% | 96.15% (86.79–99.53%) | 97.09% |
| 0.075 | 50/52 | 0 | 100.00% | 96.15% (86.79–99.53%) | 98.04% | 51/52 | 1 | 98.08% | 98.08% (89.74–99.95%) | 98.08% |
| **0.050** *(default)* | **51/52** | **0** | **100.00%** | **98.08% (89.74–99.95%)** | **99.03%** | **51/52** | **2** | **96.23%** | **98.08% (89.74–99.95%)** | **97.14%** |
| 0.040 | 51/52 | 0 | 100.00% | 98.08% (89.74–99.95%) | 99.03% | 51/52 | 2 | 96.23% | 98.08% (89.74–99.95%) | 97.14% |
| 0.030 | 51/52 | 2 | 96.23% | 98.08% (89.74–99.95%) | 97.14% | 51/52 | 5 | 91.07% | 98.08% (89.74–99.95%) | 94.44% |
| 0.025 | 52/52 | 3 | 94.55% | 100.00% (93.15–100.00%) | 97.20% | 51/52 | 8 | 86.44% | 98.08% (89.74–99.95%) | 91.89% |
| 0.020 | 52/52 | 3 | 94.55% | 100.00% (93.15–100.00%) | 97.20% | 51/52 | 11 | 82.26% | 98.08% (89.74–99.95%) | 89.47% |
| 0.010 | 52/52 | 22 | 70.27% | 100.00% (93.15–100.00%) | 82.54% | 52/52 | 36 | 59.09% | 100.00% (93.15–100.00%) | 74.29% |

### False positives at the default cutoff

| Export | Natural background FPPI | Affected / 97 | Masked CMU FPPI | Affected / 59 |
|---|---:|---:|---:|---:|
| `plate-320-int8` | 0.031 | 3 | 0.017 | 1 |
| `plate-320-fp32` | 0.031 | 3 | 0.051 | 3 |
| `plate-256-int8` | 0.021 | 2 | 0.085 | 5 |
| `plate-256-fp32` | 0.010 | 1 | 0.119 | 7 |

FPPI is false-positive boxes per image at `score > 0.05`. Natural backgrounds consist of `97` visually screened COCO128 scenes without visible plates; masked vehicles cover labeled plates plus an `8 px` margin with RGB `(114, 114, 114)` across the `59` CMU validation and test images (mask edges can trigger detections). Neither convenience sample estimates deployment false-alarm rates, and negative-scene FPPI has not yet been measured for the eight VRP exports. See [`docs/BENCHMARKS.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/BENCHMARKS.md#negative-scenes) for the YOLOv9-T baseline comparison (`0.557–0.567` natural FPPI).

### External evaluations (zero-shot)

Zero-shot evaluation of the four CMU ONNX exports (evaluated at repository revision [`a6c28f0`](https://github.com/imsobluu/thai-plate-detector/tree/a6c28f0), matching [`SHA256SUMS`](https://github.com/imsobluu/thai-plate-detector/blob/main/SHA256SUMS)) on two external CC BY 4.0 test splits without retraining or threshold retuning. Source reports: [`benchmarks/external.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/external.json) · [`benchmarks/audit.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/audit.json) · [`docs/BENCHMARKS.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/BENCHMARKS.md).

- **Overlap audit:** All seven CMU test images match AU Parking v4 test images by source filename stem and bounding-box coordinates (`IoU ≥ 0.999`), despite pixel differences from AU grayscale/equalization preprocessing. No CMU training or validation stem matched AU or VRP. Within CMU v1, [`benchmarks/audit.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/audit.json) found `0` exact pixel duplicates across splits, but `10` validation and `2` test photos share timestamp prefixes with training photos (possible related captures or batch uploads). Neither external split contained exact grayscale matches or `32 × 32` grayscale Pearson correlation `≥ 0.95` against any of the `200` CMU images; within-split similar scenes were retained (`4` AU and `14` VRP images matched an earlier sample at correlation `≥ 0.95`). Do not pool CMU and AU test sets as independent observations.

#### 1. Vehicle Registration Plates (`test.zip`, VRP)

- **Source:** [`keremberke/license-plate-object-detection`](https://huggingface.co/datasets/keremberke/license-plate-object-detection/tree/a51194c739991abb50ac8afe14704aa99a66cf51/data) (`test.zip`, SHA-256 `8fbc65b333765e9883ba0a86a767c87875c6e1a420ff9eb6c411ed9e58155026`, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))
- **Composition:** `882` images with `902` labeled plates; `0` empty scenes; country distribution unverified. Evaluated zero-shot for the CMU family (see [VRP test accuracy](#vrp-test-accuracy) for in-domain VRP family scores and [`docs/BENCHMARKS.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/BENCHMARKS.md#external-test-on-vehicle-registration-plates) for YOLOv9-T baselines):

| Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/902) | Recall 95% CI | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-320-int8` | 68.96% | 30.20% | 33.40% | 47.34% | 85.88% | 56.65% (511/902) | 53.35%–59.92% | 84 | 68.27% |
| `plate-320-fp32` | 67.19% | 28.77% | 32.78% | 47.25% | 83.05% | 54.88% (495/902) | 51.56%–58.16% | 101 | 66.09% |
| `plate-256-int8` | 66.62% | 30.97% | 34.84% | 48.27% | 80.47% | 57.54% (519/902) | 54.24%–60.79% | 126 | 67.10% |
| `plate-256-fp32` | 67.15% | 32.69% | 35.29% | 48.40% | 79.85% | 57.98% (523/902) | 54.68%–61.23% | 132 | 67.18% |

#### Detection accuracy by plate size on VRP

COCO `AP50–95` stratified by annotated box area in source image pixels (`Small`: `< 1,024 px²`, `151` plates; `Medium`: `1,024–9,215 px²`, `707` plates; `Large`: `≥ 9,216 px²`, `44` plates). CMU v1 contains `0` COCO-small plates across all splits, and all four CMU exports score below `3%` AP50–95 on VRP small plates. All twelve exports are listed below with evaluation status labeled (CMU rows from [`benchmarks/external.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/external.json); VRP rows from [`benchmarks/vrp-test.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/vrp-test.json)):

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

#### 2. AU Parking v4 (`test` split) — Full test result (`all`)

- **Source:** [AU Parking v4 (`au-parking-ffplf/license-plate-eql7j`)](https://universe.roboflow.com/au-parking-ffplf/license-plate-eql7j) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), evaluated via verified mirror [`llsrwsaint225/Thai-License-Plate-Dataset` (`test/` at `537587b2`)](https://github.com/llsrwsaint225/Thai-License-Plate-Dataset/tree/537587b2dbb1b622c5b0da373d4651d64e6b5f4c/test) (`1,632` files verified)
- **Composition:** `816` images and `840` labels; grayscale stretched squares with adaptive equalization; `657` ground-truth boxes span the entire frame. Primary full-split (`all`) result:

| Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/840) | Recall 95% CI | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-320-int8` | 11.55% | 9.05% | 7.69% | 8.80% | 66.92% | 10.60% (89/840) | 8.60%–12.88% | 44 | 18.29% |
| `plate-320-fp32` | 11.59% | 9.32% | 7.79% | 8.83% | 67.41% | 10.83% (91/840) | 8.81%–13.13% | 44 | 18.67% |
| `plate-256-int8` | 11.56% | 9.51% | 7.55% | 8.81% | 66.92% | 10.60% (89/840) | 8.60%–12.88% | 44 | 18.29% |
| `plate-256-fp32` | 11.42% | 9.28% | 7.38% | 8.51% | 59.48% | 10.83% (91/840) | 8.81%–13.13% | 62 | 18.33% |

#### AU Parking v4 — Exploratory scale breakdown (separate from full test result)

In the overlap sensitivity check ([`benchmarks/sensitivity.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/sensitivity.json)), excluding the seven CMU-matching stems from `under_half` (`101` images, `124` plates) moved `plate-320-int8` recall from `89/131` (`67.94%`) to `82/124` (`66.13%`). The exploratory scale partitions below retain the full AU split and are reported strictly separately from the primary `all` score above:

- **Exploratory `under_half` (`108` images, `131` plates; widest labeled plate `< 50%` of frame width):**

| Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/131) | Recall 95% CI | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-320-int8` | 75.99% | 55.92% | 49.18% | 56.41% | 96.74% | 67.94% (89/131) | 59.23%–75.82% | 3 | 79.82% |
| `plate-320-fp32` | 76.54% | 57.68% | 49.66% | 56.64% | 97.85% | 69.47% (91/131) | 60.82%–77.21% | 2 | 81.25% |
| `plate-256-int8` | 74.97% | 60.81% | 48.08% | 54.05% | 93.68% | 67.94% (89/131) | 59.23%–75.82% | 6 | 78.76% |
| `plate-256-fp32` | 75.11% | 59.85% | 47.53% | 53.51% | 92.86% | 69.47% (91/131) | 60.82%–77.21% | 7 | 79.48% |

- **Exploratory `half_or_more` (`708` images, `709` plates, including the `657` full-frame boxes; widest plate `≥ 50%` of frame width):**

| Export | mAP@50 | mAP@75 | mAP@50–95 | AR@100 | Precision | Recall (TP/709) | Recall 95% CI | FP | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plate-320-int8` | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% (0/709) | 0.00%–0.52% | 41 | 0.00% |
| `plate-320-fp32` | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% (0/709) | 0.00%–0.52% | 42 | 0.00% |
| `plate-256-int8` | 0.00% | 0.00% | 0.00% | 0.45% | 0.00% | 0.00% (0/709) | 0.00%–0.52% | 38 | 0.00% |
| `plate-256-fp32` | 0.00% | 0.00% | 0.00% | 0.20% | 0.00% | 0.00% (0/709) | 0.00%–0.52% | 55 | 0.00% |

*(On `half_or_more`, `plate-256-int8` and `plate-256-fp32` recorded non-zero but `< 0.001%` ranked `mAP@50` and `0` true positives above `0.05`.)*

### Latency, memory, and resource footprint

Unified single-pass latency and peak RSS for all twelve shipped exports plus RT-DETRv2 FP32 on the `52` CMU validation images are reported in [Shared CMU validation and RT-DETR comparison](#shared-cmu-validation-and-rt-detr-comparison) ([`docs/REFERENCE.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/REFERENCE.md), [`benchmarks/reference.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/reference.json)).

Separately, the four CMU exports and the two [Open Image Models](https://github.com/ankandrew/open-image-models) YOLOv9-T plate detectors (`256`, `384`) were benchmarked in a two-pass reversed-order container suite on an Apple M2 running Linux ARM64 with one ONNX Runtime CPU thread (spinning off), `0.5 vCPU`, `512 MiB` RAM, and no swap (`118` pooled CMU valid+test samples including ZIP reads; [`benchmarks/comparison.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/comparison.json)). Timings exclude model startup, HTTP, queueing, and OCR.

| Model | Graph mean (ms) | Pipeline mean (ms) | Pipeline median (ms) | Pipeline p95 (ms) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| `plate-320-int8` | 33.8 | 44.3 | 23.7 | 86.6 | 96.7 |
| `plate-320-fp32` | 73.1 | 80.5 | 87.7 | 102.6 | 109.3 |
| `plate-256-int8` | 22.0 | 27.4 | 13.5 | 67.6 | 94.2 |
| `plate-256-fp32` | 50.1 | 57.6 | 71.5 | 98.4 | 104.1 |
| `YOLOv9-T 256` | 59.4 | 69.0 | 76.4 | 108.4 | 102.1 |
| `YOLOv9-T 384` | 143.9 | 153.6 | 117.4 | 285.7 | 115.5 |

Graph time includes NMS for the YOLOv9-T end-to-end graphs only; pipeline time includes ZIP read, JPEG decode, letterboxing, normalization, inference, and NMS across all six models. Complete baseline comparisons and reproduction commands are in [`docs/BENCHMARKS.md`](https://github.com/imsobluu/thai-plate-detector/blob/main/docs/BENCHMARKS.md).

![Latency, average precision, and peak memory on the six-model CMU comparison](https://raw.githubusercontent.com/imsobluu/thai-plate-detector/main/docs/comparison.svg)

![CMU validation and external VRP test recall for CMU exports and YOLOv9-T baselines](https://raw.githubusercontent.com/imsobluu/thai-plate-detector/main/docs/recall.svg)

## Limitations, failure modes, and ethical considerations

### Known limitations and observed failure modes

1. **Failure on pre-cropped or full-frame plates (`≥ 50%` width):** Across `708` images (`709` plates, `657` full-frame boxes) in the AU Parking v4 `half_or_more` slice, all four CMU exports recorded `0/709` recall (`0.00%`, 95% CI `0.00%–0.52%`) and `38–55` false positives. The detectors require vehicle/scene context around the plate.
2. **Small plates and domain shift (CMU family):** CMU v1 contains `0` COCO-small plates across all splits and `141` training images. Zero-shot recall dropped from `98.08%` on CMU v1 validation to `54.88%–57.98%` on VRP (`1.82%–2.68%` small-plate AP50–95) and `67.94%–69.47%` on AU `under_half` (grayscale stretched squares with adaptive equalization).
3. **VRP dataset coverage and unmeasured negative FPPI:** Country distribution in VRP v1 is unverified, VRP test contains `0` empty plate-free scenes, and negative-scene FPPI has not yet been measured for the eight VRP exports.
4. **Exploratory `0.05` threshold and cross-model calibration:** Neither CMU v1, VRP, nor AU Parking v4 contains empty plate-free scenes. Confidence calibration differs across model families and architectures; validate and retune `--threshold` on target scenes including negatives.
5. **Calibration aspect ratio difference:** All `141` CMU calibration images were `640 × 640` squares resized without `(114, 114, 114)` padding, whereas VRP INT8 calibration used `160` letterboxed training images. Validate non-square aspect ratios separately on target cameras.
6. **Top-3 CLI output cap and EXIF boundary:** `detect.py` CLI returns at most `3` detections per image (Python `detect()` allows `max_detections` `1..100`). Only the CLI applies `ImageOps.exif_transpose`; Python callers must pass pre-oriented images.

### Privacy, legal, and ethical considerations

- **Personal data:** Vehicle images and license plates can identify vehicle owners or drivers and may be regulated as personal data (for example, under Thailand's PDPA, GDPR, or comparable local regulations).
- **Local-only processing:** All exports execute locally on CPU without transmitting images to external services. Deployers remain responsible for lawful collection, notice/consent where applicable, data minimization, retention limits, and secure storage of imagery and downstream OCR outputs.
- **Human oversight:** Do not rely on automated detections alone for high-stakes or consequential outcomes (such as fines, access revocation, or legal evidence); include human verification and domain-specific auditing.

## Training details and reproducibility

### Training and quantization procedure

All six checkpoints were fine-tuned from COCO-pretrained [`yolov8n.pt`](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt) (verified SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`) on CUDA using [`training/requirements.txt`](https://github.com/imsobluu/thai-plate-detector/blob/main/training/requirements.txt) (PyTorch, inference dependencies, Ultralytics `8.4.165`, PyYAML, and ONNX `1.23.2`), with third-party Ultralytics trackers disabled:

- **CMU family ([`training/train.py`](https://github.com/imsobluu/thai-plate-detector/blob/main/training/train.py)):** Enforces exact CMU v1 split counts (`141` train, `52` valid `640 × 640` `.jpg` images; normalized archive SHA-256 `cba51c861519aae0f1bd9f6b1d946e306fa06f497de8b6f8b9a8c88b07119189` in [`benchmarks/results.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/results.json)), converts polygons to axis-aligned boxes, excludes the `7`-image `test` split, and trains independently at `320` and `256` for `15` epochs (`AdamW`, `lr0=0.001`, batch `16`, `seed=17`, `patience=5`, `amp=False`, `fliplr=0`, `flipud=0`, `mosaic=0`, `close_mosaic=0`; best checkpoint `best.pt` at epoch `13` in [`training/320.csv`](https://github.com/imsobluu/thai-plate-detector/blob/main/training/320.csv) and [`training/256.csv`](https://github.com/imsobluu/thai-plate-detector/blob/main/training/256.csv)). Exports FP32 ONNX (`opset=17`, `simplify=False`, `dynamic=False`, `half=False`, `nms=False`, `batch=1`) and performs static MinMax QDQ INT8 quantization (`QInt8` activations, per-channel symmetric `QInt8` weights on `63/64` `Conv` nodes, `/model.22/dfl/conv/Conv` kept FP32) calibrated on the `141` training images.
- **VRP family ([`training/train_vrp.py`](https://github.com/imsobluu/thai-plate-detector/blob/main/training/train_vrp.py), [`training/quantize_vrp.py`](https://github.com/imsobluu/thai-plate-detector/blob/main/training/quantize_vrp.py)):** Prepares deduplicated splits (`valid` before `train`: `1,765` validation, `6,176` training; `test` excluded), trains independently at `256`, `320`, `480`, and `640` for `15` epochs (`AdamW`, `lr0=0.001`, batch `64`, `seed=17`, `patience=5`, mixed precision, `fliplr=0`, `flipud=0`, `mosaic=0`; pre-quantization logs in [`training/vrp-256.csv`](https://github.com/imsobluu/thai-plate-detector/blob/main/training/vrp-256.csv), [`training/vrp-320.csv`](https://github.com/imsobluu/thai-plate-detector/blob/main/training/vrp-320.csv), [`training/vrp-480.csv`](https://github.com/imsobluu/thai-plate-detector/blob/main/training/vrp-480.csv), and [`training/vrp-640.csv`](https://github.com/imsobluu/thai-plate-detector/blob/main/training/vrp-640.csv)), exports opset-17 FP32 ONNX, and applies CPU static MinMax QDQ INT8 quantization calibrated on `160` deterministically sampled (`seed=17`) letterboxed training images (`63/64` `Conv` nodes quantized, `/model.22/dfl/conv/Conv` kept FP32).

### Reproduction commands

```sh
# 1. Verify shipped weights and unit tests
sha256sum -c SHA256SUMS        # macOS: shasum -a 256 -c SHA256SUMS
python -m unittest -q

# 2. Reproduce accuracy and curves on CMU v1 and VRP test
python -m pip install pycocotools==2.0.11
python accuracy.py /path/to/cmu.zip
python benchmark.py /path/to/cmu.zip --size 320 --precision int8 --split valid
python vrp_eval.py /path/to/vrp-test.zip
python vrp_curves.py /path/to/vrp-test.zip --output runs/vrp-curves.json

# 3. Rebuild CMU weights on CUDA (writes to runs/320 and runs/256, exist_ok=False)
python training/train.py /path/to/cmu.zip /path/to/yolov8n.pt 320
python training/train.py /path/to/cmu.zip /path/to/yolov8n.pt 256

# 4. Rebuild VRP weights on CUDA and quantize/stamp on CPU
python training/train_vrp.py prepare --zips-dir /path/to/vrp-archives --work-dir runs/vrp
python training/train_vrp.py train --work-dir runs/vrp --base /path/to/yolov8n.pt --sizes 256 320 480 640
python training/quantize_vrp.py quantize --vrp-dir runs/vrp/vrp --fp32-dir runs/vrp/outputs --output-dir runs/vrp-staged/models --sha256sums runs/vrp-staged/SHA256SUMS
```

### Rebuilding and verifying the exports

The FP32 exports identify PyTorch `2.14.1` as the exporter. Known package versions are recorded in [`benchmarks/environment.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/environment.json); the original GPU model, CUDA driver, and full lockfile were not recorded. Capture versions for new runs, verify graph complexity, and stage packaged exports outside `models/`:

```sh
python training/environment.py --mode runtime --output runs/environment.json
python training/complexity.py --check benchmarks/complexity.json
python training/complexity.py --family vrp --check benchmarks/vrp-complexity.json
python training/package.py package --runs-dir runs --models-dir runs/staged/models --sha256sums runs/staged/SHA256SUMS --log runs/staged/packaging-log.json
```

[`benchmarks/packaging.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/packaging.json) verifies that stamping only the ONNX `description` field reproduces all four published CMU files byte-for-byte, and [`benchmarks/vrp-packaging.json`](https://github.com/imsobluu/thai-plate-detector/blob/main/benchmarks/vrp-packaging.json) records the source, serialized graph, and packaged SHA-256 digests for all eight VRP exports (pass `--verify-vrp-packaging benchmarks/vrp-packaging.json` to [`training/quantize_vrp.py`](https://github.com/imsobluu/thai-plate-detector/blob/main/training/quantize_vrp.py) when verifying original pre-packaging VRP exports).

## License, attribution, and citation

- **License:** [GNU AGPL v3](https://github.com/imsobluu/thai-plate-detector/blob/main/LICENSE). Derived from [Ultralytics YOLOv8n](https://github.com/ultralytics/ultralytics) via fine-tuning, ONNX export, and static quantization; see [Ultralytics licensing](https://www.ultralytics.com/license).
- **Training and in-domain evaluation datasets:**
  - **CMU family:** CMU, [Thailand License Plates v1](https://universe.roboflow.com/cmu-tbqef/thailand-license-plates-uzyyl), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (polygon annotations converted to enclosing rectangles; source images excluded).
  - **VRP family:** Augmented Startups, [Vehicle Registration Plates v1](https://universe.roboflow.com/augmented-startups/vehicle-registration-plates-trudk/dataset/1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), via [`keremberke/license-plate-object-detection` (`data/` at `a51194c7`)](https://huggingface.co/datasets/keremberke/license-plate-object-detection/tree/a51194c739991abb50ac8afe14704aa99a66cf51/data).
- **External zero-shot evaluation datasets (CMU family):**
  - AU Parking, [AU Parking v4 (`license-plate-eql7j`)](https://universe.roboflow.com/au-parking-ffplf/license-plate-eql7j), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), evaluated via verified mirror [`llsrwsaint225/Thai-License-Plate-Dataset` (`test/` at `537587b2`)](https://github.com/llsrwsaint225/Thai-License-Plate-Dataset/tree/537587b2dbb1b622c5b0da373d4651d64e6b5f4c/test).
  - Vehicle Registration Plates v1 (`test.zip` at `a51194c7`), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Negative control background sample:** [Ultralytics COCO128](https://docs.ultralytics.com/datasets/detect/coco128/) (`97` selected scenes without visible plates).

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
