
# def build_embedding_space(dataset):
#     loader = torch.utils.data.DataLoader(dataset, batch_size=10000,
#                                          shuffle=False)
#     data_iter = iter(loader)
#     images, labels = data_iter.next()
#     images = images.numpy()

#     input_shape = images.shape[1:]
#     input_size = np.prod(input_shape)

#     output_classes = len(set(labels.numpy()))

#     pixel_mean = np.mean(images)
#     pixel_std = np.std(images)
#     pixel_skewness = skew(images.flatten())
#     pixel_kurtosis = kurtosis(images.flatten())

#     color_channels = images.shape[1] if len(images.shape) > 3 else 1

#     pixel_entropy = entropy(np.histogram(images.flatten(), bins=256,
#                                          density=True)[0])

#     edges = np.mean([cv2.Canny(image.squeeze(), 100, 200).mean() \
#                      for image in images])

#     hog_features = np.mean([hog(image.squeeze(), pixels_per_cell=(8, 8),
#                                 cells_per_block=(2, 2),
#                                 feature_vector=True).mean() \
#                             for image in images])

#     avg_objects = np.mean([cv2.connectedComponents(cv2.threshold\
#      (image.squeeze(), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])[0] \
#                            for image in images])

#     return [input_size, output_classes, pixel_mean, pixel_std, pixel_skewness,
#             pixel_kurtosis, color_channels, pixel_entropy, edges,
#             hog_features, avg_objects]

# transform = transforms.Compose([transforms.ToTensor()])
# cifar10 = datasets.CIFAR10(root='./data', train=True, download=True,
#                            transform=transform)
# mnist = datasets.MNIST(root='./data', train=True, download=True,
#                        transform=transform)
# permuted_mnist = datasets.MNIST(root='./data', train=True, download=True,
#                                 transform=transform)
# cifar100 = datasets.CIFAR100(root='./data', train=True, download=True,
#                              transform=transform)

# np.random.seed(0)
# perm = np.random.permutation(28*28)
# permuted_mnist.data = torch.from_numpy(permuted_mnist.data.numpy()\
#                                        .reshape(-1, 28*28)[:, perm]\
#                                        .reshape(-1, 28, 28))

# stats_cifar10 = calculate_statistics(cifar10)
# stats_mnist = calculate_statistics(mnist)
# stats_permuted_mnist = calculate_statistics(permuted_mnist)
# stats_cifar100 = calculate_statistics(cifar100)

# stats = {
#     "CIFAR10": stats_cifar10,
#     "MNIST": stats_mnist,
#     "Permuted MNIST": stats_permuted_mnist,
#     "CIFAR100": stats_cifar100
# }

# distances = {}
# datasets = list(stats.keys())
# for i in range(len(datasets)):
#     for j in range(i+1, len(datasets)):
#         dist = euclidean(stats[datasets[i]], stats[datasets[j]])
#         distances[f"{datasets[i]} vs {datasets[j]}"] = dist

# distances_df = pd.DataFrame.from_dict(distances, orient='index',
#                                       columns=['Distance'])

