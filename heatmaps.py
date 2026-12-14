import matplotlib.pyplot as plt
import numpy as np

def create_heatmap(data, plot_title, filename, gammas, lambdas):
    plt.imshow(data, cmap="RdYlGn")
    for i in range(len(gammas)):
        for k in range(len(lambdas)):
            if data[i][k] is not np.nan:
                plt.annotate(data[i][k], xy=(k, i), ha='center', va='center', color='black')
    plt.colorbar(shrink=0.5)
    plt.xticks(ticks=[i for i in range(len(lambdas))], labels=lambdas)
    plt.yticks(ticks=[i for i in range(len(gammas))], labels=gammas)
    plt.xlabel("λ")
    plt.ylabel("γ")
    plt.title(plot_title)
    plt.tight_layout()
    plt.savefig(f"results/{filename}.png")
    plt.close()

if __name__ == "__main__":
    # TODO: don't hardcode these
    gammas = ["METIS", 0, 1]
    lambdas = ["METIS", -1, -0.5, 0, 0.5, 1]
    roman_metis_acc = 47.62
    roman_metis_epoch = 0.075
    pubmed_metis_acc = 88.86
    pubmed_metis_epoch = 0.058
    roman_acc = [[roman_metis_acc, np.nan, np.nan, np.nan, np.nan, np.nan],
                 [np.nan, 47.90, 47.90, 47.89, 47.91, 47.91],
                [np.nan, 47.52, 47.88, 47.77, 47.93, 47.59]]
    pubmed_acc = [[pubmed_metis_acc, np.nan, np.nan, np.nan, np.nan, np.nan],
                  [np.nan, 89.02, 89.05, 88.85, 88.91, 88.81],
                [np.nan, 89.00, 88.78, 88.99, 88.83, 89.21]]
    roman_epoch = [[roman_metis_epoch, np.nan, np.nan, np.nan, np.nan, np.nan],
                   [np.nan, 0.061, 0.062, 0.074, 0.067, 0.063],
                [np.nan, 0.063, 0.055, 0.066, 0.062, 0.051]]
    pubmed_epoch = [[pubmed_metis_epoch, np.nan, np.nan, np.nan, np.nan, np.nan],
                    [np.nan, 0.056, 0.056, 0.055, 0.057, 0.058],
                    [np.nan, 0.059, 0.065, 0.054, 0.057, 0.055]]
    
    roman = {"acc":roman_acc, "epoch":roman_epoch, "name":"Roman-Empire"}
    pubmed = {"acc":pubmed_acc, "epoch":pubmed_epoch, "name":"PubMed"}

    for data in [roman, pubmed]:
        create_heatmap(data["acc"], f"Mean accuracies (%) for {data["name"]}", f"{data["name"]}_acc", gammas, lambdas)
        create_heatmap(data["epoch"], f"Mean epoch times (s) for {data["name"]}", f"{data["name"]}_epoch", gammas, lambdas)

