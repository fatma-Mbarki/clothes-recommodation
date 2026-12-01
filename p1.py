"""
Exploratory Data Analysis (EDA) on a dataset related to research on Music Therapy.
The goal is to explore the potential correlations between participants' favorite music genres and their mental health.
The aim is to uncover meaningful connections between music preferences and mental health, which can contribute to the effective
application of Music Therapy and provide valuable insights into the psychological impact of different music genres. 🎼🧠
"""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import missingno as msno
import warnings




#load dataset from csv file
data = pd.read_csv("mxmh_survey_results.csv")
df=data.copy()

#print dataframe columns
print(df.columns)
'''
def check_df(df:object,head : object=5)-> object :
    print("\nShape")
    print(df.shape)
    print("\nTypes")
    print(df.dtypes)
    print("\nNANs")
    print(df.isnull().sum())
    print("\nInfo")
    print(df.info())

check_df(df)
'''
#look for duplicates to remove it
print('Number of duplicated rows : ',len(df[df.duplicated()]))  # no duplicated rows found
# visualize missing value for each clumn
msno.bar(df, color='#3E1F47')
plt.show()

# row with missing BPM
print(df[df['BPM'].isnull()])

# Remove columns whose null values are less than 10
df.dropna(subset=['Age','Primary streaming service','While working','Instrumentalist',
                  'Composer','Foreign languages','Music effects'],inplace=True)

# Since BPM has a lot of null values, we can replace them with the median value
df[df.columns[df.isnull().any()]].isnull().sum()
df['BPM']=df['BPM'].fillna(df['BPM'].median())

# finding unique data
df.apply(lambda x: len(x.unique()))
#creat a dataframe with the possible unique values for each column
unique = df.nunique().sort_values()
unique_values = df.apply(lambda x: x.unique())
val_df=pd.DataFrame({'Number of Unique Values': unique, 'Unique Values': unique_values})

print(val_df.head())

############## VISUALIZATION  ################
df1 = ['Age','Hours per day','BPM','Anxiety','Depression','Insomnia','OCD']
def correlated_map(dataframe, plot=False):
    corr = df[df1].corr()
    if plot:
        plt.figure(figsize=(25,12))
        sns.heatmap(corr, cmap="mako", annot=True, linewidths=.6 , cbar = False)
        plt.xticks(rotation=60, size=10)
        plt.yticks(size=10)
        plt.title('Analysis of Correlations', size=14)
        plt.show()
correlated_map(df, plot=True)


sns.pairplot(data=df[df1], diag_kind='kde',hue="BPM",palette='PRGn',corner=True)
plt.show()


dff = ['Hours per day','BPM','Anxiety','Depression','Insomnia','OCD']
fig=plt.figure(figsize=(25,18))
for i,col in enumerate(dff):
    ax=fig.add_subplot(3,2,i+1)
    sns.scatterplot(x='Age',y=col,hue='Age',data=df,palette="mako")
plt.show()

####
dff = ['Age','Hours per day','BPM','Depression','Insomnia','OCD']
fig=plt.figure(figsize=(25,18))
for i,col in enumerate(dff):
    ax=fig.add_subplot(3,2,i+1)
    sns.scatterplot(x='Anxiety',y=col,hue='Age',data=df,palette="mako")
plt.show()

#########
dff = ['Age','Hours per day','BPM','Anxiety','Depression','OCD']
fig=plt.figure(figsize=(25,18))
for i,col in enumerate(dff):
    ax=fig.add_subplot(3,2,i+1)
    sns.scatterplot(x='Insomnia',y=col,hue='Age',data=df,palette="mako")
plt.show()

######
dff = ['Age','Hours per day','BPM','Anxiety','Depression','Insomnia']
fig=plt.figure(figsize=(25,18))
for i,col in enumerate(dff):
    ax=fig.add_subplot(3,2,i+1)
    sns.scatterplot(x='OCD',y=col,hue='Age',data=df,palette="mako")
plt.show()

######
# measure of skewness
df[df1].skew(axis = 0, skipna = True)

#########
dff = (dff.rename(columns={
    'Frequency [Classical]': 'Classical',
    'Frequency [Country]': 'Country',
    'Frequency [EDM]': 'EDM',
    'Frequency [Folk]': 'Folk',
    'Frequency [Gospel]': 'Gospel',
    'Frequency [Hip hop]': 'Hip hop',
    'Frequency [Jazz]': 'Jazz',
    'Frequency [K pop]': 'K pop',
    'Frequency [Latin]': 'Latin',
    'Frequency [Lofi]': 'Lofi',
    'Frequency [Metal]': 'Metal',
    'Frequency [Pop]': 'Pop',
    'Frequency [R&B]': 'R&B',
    'Frequency [Rap]': 'Rap',
    'Frequency [Rock]': 'Rock',
    'Frequency [Video game music]': 'Games music'}))



figure, axes = plt.subplots(4, 4, figsize=(18, 10))
genres = ['Classical', 'Country', 'EDM', 'Folk', 'Gospel', 'Hip hop', 'Jazz', 'K pop', 'Latin', 'Lofi', 'Metal', 'Pop', 'R&B', 'Rap', 'Rock', 'Games music']
palette = 'mako'
for i, genre in enumerate(genres):
    row = i // 4
    col = i % 4
    ax = sns.countplot(ax=axes[row, col], x=dff[genre], palette=palette)
    total = len(dff[genre])
    for p in ax.patches:
        percentage = '{:.1f}%'.format(100 * p.get_height() / total)
        x = p.get_x() + p.get_width() / 2 - 0.05
        y = p.get_height()
        ax.annotate(percentage, (x, y), ha='center', va='bottom')
plt.tight_layout()
plt.show()


figure,axes=plt.subplots(2,2,figsize=(30,15))
sns.lineplot(ax=axes[0,0],x=dff['Fav genre'],y=dff['Insomnia'],ci=None,color='#4D194D')
sns.lineplot(ax=axes[0,1],x=dff['Fav genre'],y=dff['OCD'],ci=None,color='#272640')
sns.lineplot(ax=axes[1,0],x=dff['Fav genre'],y=dff['Depression'],ci=None,color='#1B3A4B')
sns.lineplot(ax=axes[1,1],x=dff['Fav genre'],y=dff['Anxiety'],ci=None,color='#006466')
plt.tight_layout()
for ax in axes.flat:
    ax.set_xticklabels(ax.get_xticklabels(), rotation=60)
plt.show()

'''
Participants exhibiting high levels of insomnia show a preference for gospel music over country music. 
Those with high OCD tend to favor Lofi and Rap genres the most. 
Similarly, individuals experiencing high levels of depression show a preference for Lofi and Hip hop music. 
Lastly, participants with high levels of anxiety tend to listen most to Folk, K-pop, Jazz, and Rock music genres.

Insomnia: Individuals with insomnia may find solace in calming and soothing music like gospel,
 which could potentially help them relax or distract from their sleep difficulties.

OCD: Lofi and Rap music genres, characterized by repetitive beats and rhythms, 
might appeal to individuals with OCD tendencies who seek comfort in structured patterns or rhythms.

Depression: Lofi and Hip hop music, often expressing introspective themes and emotions, 
could resonate with those experiencing depression, offering a way to connect emotionally with the music.

Anxiety: Folk, K-pop, Jazz, and Rock music genres vary widely in style but may offer different forms of emotional release 
or distraction for individuals dealing with anxiety, depending on personal preference for rhythmic complexity, lyrical content, or instrumental elements.

'''

sns.catplot(
    data=dff.sort_values("Fav genre"),
    x="Fav genre", y="BPM", kind="boxen",height=6, aspect=2,width = 0.5,showfliers=False, palette='mako')
plt.xticks(rotation = 90)
plt.title('Genre vs BPM')
plt.ylim(50, 210)
plt.show()

#######
figure,axes=plt.subplots(3,2,figsize=(20,10))
sns.barplot(ax=axes[0,0],x=dff['Fav genre'],y=dff['Age'],hue=dff['Music effects'],palette="mako")
sns.barplot(ax=axes[0,1],x=dff['Fav genre'],y=dff['Hours per day'],hue=dff['Music effects'],palette="mako")
sns.barplot(ax=axes[1,0],x=dff['Fav genre'],y=dff['Insomnia'],hue=dff['Music effects'],palette="mako")
sns.barplot(ax=axes[1,1],x=dff['Fav genre'],y=dff['OCD'],hue=dff['Music effects'],palette="mako")
sns.barplot(ax=axes[2,0],x=dff['Fav genre'],y=dff['Depression'],hue=dff['Music effects'],palette="mako")
sns.barplot(ax=axes[2,1],x=dff['Fav genre'],y=dff['Anxiety'],hue=dff['Music effects'],palette="mako")
plt.tight_layout()
plt.show()



'''
Based on the above charts, the following observations can be made:

Gospel Music: Most commonly listened to by individuals experiencing insomnia and in older age groups, where it has been reported to help improve the condition.

Lofi Music: Predominantly favored by individuals dealing with OCD, Anxiety, and Depression, typically in their mid-20s. It has shown to improve these conditions among participants.

Video Game Music: Shows a detrimental effect on all mental health conditions and should therefore be avoided. Listeners are usually in their early 20s, suggesting potential impacts on social functioning.

R&B, Jazz, K-pop, Country, EDM, Hip hop, Folk, Metal, and Latin Music: Generally either have a positive impact in improving mental health conditions or have no discernible negative effects reported.

Rock Music: Should be avoided by individuals dealing with Insomnia and Depression due to its potential to worsen these conditions more than improve them.

Classical Music: Should be avoided by individuals dealing with OCD, Anxiety, and Depression as it has a higher likelihood of worsening these conditions compared to improving them. However, it shows potential for improving Insomnia.

Listening Habits: Listening to Lofi and Gospel music for 4-6 hours has been associated with improvements in the mentioned conditions. Conversely, even 2 hours of exposure to Video Game music and pop has shown worsening effects in some participants.

Anxiety Levels:

All listeners have some degree of anxiety, but those who favor Rock, Jazz, K-pop, Hip hop, Pop, and Folk music are particularly affected, with anxiety levels exceeding 6. This suggests that these genres might be associated with higher stress or anxiety, possibly due to their energetic or emotionally charged nature.
Insomnia Levels:

Generally, listeners experience low levels of insomnia (below 4). However, those who listen to Metal, Lofi, and Gospel music experience higher levels of insomnia. This could be due to the intense or calming effects of these genres, which might impact sleep patterns differently.
OCD Levels:

OCD tendencies are more pronounced in listeners of Rap and Lofi music, with maximum levels above 3. This indicates a potential correlation between these genres and obsessive-compulsive behaviors or traits.
Depression Levels:

High levels of depression (above 5) are noted among listeners of Lofi, Hip hop, and Rock music. These genres might resonate more with individuals experiencing depressive symptoms or might influence mood negatively.
Mental Health Improvements and Deteriorations:

While music generally provides therapeutic benefits, listeners of Rock, Video Game Music, Pop, Rap, and Classical music often experience worsening conditions. This suggests that these genres might exacerbate mental health issues for some individuals.
OCD and Music: Listeners of Rock, Video Game Music, Pop, Rap, and Classical music show varying levels of OCD, with the highest levels found among Classical music listeners. This might be due to the structured and repetitive nature of Classical music, which could influence obsessive behaviors.

Anxiety and Music: Anxiety is present in listeners of Rock, Video Game Music, Pop, and Classical music, with Video Game Music listeners exhibiting the highest levels. The immersive and often intense nature of Video Game Music might contribute to increased anxiety.

Insomnia and Music: Insomnia is notably present among listeners of Rock, Video Game Music, Pop, and Classical music. The stimulating nature of these genres, particularly Video Game Music, might disrupt sleep patterns.

Depression and Music: High levels of depression are found among listeners of Rock, Video Game Music, Pop, and Classical music. These genres might either attract listeners who are already depressed or contribute to depressive moods.

These insights underscore the importance of considering musical preferences and their potential impact on mental health conditions, highlighting certain genres that may be beneficial or detrimental depending on individual circumstances.

It's evident that various types of music can profoundly influence an individual's mental state. Therefore, considering one's current mood, overall disposition, and the duration of music exposure, recommendation systems in music applications can effectively suggest genres that potentially alleviate or improve their mental condition.
Music has a unique ability to evoke emotions and alter psychological states. For instance, genres like Gospel and Lofi have shown positive impacts on listeners dealing with specific conditions such as insomnia, OCD, anxiety, and depression. These findings suggest that tailored music recommendations can play a crucial role in enhancing mental well-being

'''

# Creating a mapping based on EDA conclusions
"""
# Impact categories for genres
genre_impact = {
    "Gospel": {"Insomnia": "improve", "Anxiety": "neutral", "Depression": "neutral"},
    "Lofi": {"Insomnia": "neutral", "Anxiety": "improve", "Depression": "improve"},
    "Video Game Music": {"Insomnia": "detrimental", "Anxiety": "detrimental", "Depression": "detrimental"},
    "R&B": {"Insomnia": "improve", "Anxiety": "improve", "Depression": "improve"},
    "Jazz": {"Insomnia": "neutral", "Anxiety": "neutral", "Depression": "neutral"},
    "K-pop": {"Insomnia": "neutral", "Anxiety": "neutral", "Depression": "neutral"},
    "Country": {"Insomnia": "neutral", "Anxiety": "neutral", "Depression": "neutral"},
    "EDM": {"Insomnia": "neutral", "Anxiety": "neutral", "Depression": "neutral"},
    "Hip hop": {"Insomnia": "neutral", "Anxiety": "neutral", "Depression": "neutral"},
    "Folk": {"Insomnia": "neutral", "Anxiety": "neutral", "Depression": "neutral"},
    "Metal": {"Insomnia": "neutral", "Anxiety": "neutral", "Depression": "neutral"},
    "Latin": {"Insomnia": "neutral", "Anxiety": "neutral", "Depression": "neutral"},
    "Rock": {"Insomnia": "detrimental", "Anxiety": "neutral", "Depression": "detrimental"},
    "Classical": {"Insomnia": "improve", "Anxiety": "detrimental", "Depression": "detrimental"},
    "Pop": {"Insomnia": "neutral", "Anxiety": "detrimental", "Depression": "detrimental"},
    "Rap": {"Insomnia": "neutral", "Anxiety": "neutral", "Depression": "detrimental"}
}

# Converting the mapping to a DataFrame for easier inspection
genre_impact_df = pd.DataFrame.from_dict(genre_impact, orient="index")
genre_impact_df.reset_index(inplace=True)
genre_impact_df.rename(columns={"index": "Genre"}, inplace=True)

# Displaying the impact DataFrame
print(genre_impact_df)


# Function to recommend genres based on user mental health profile
def recommend_genres(user_profile, impact_df):
    """
    #Recommends music genres based on the user's mental health profile.

    #Parameters:
     #   user_profile (dict): Dictionary with conditions (e.g., {"Insomnia": True, "Anxiety": False, "Depression": True}).
      #  impact_df (pd.DataFrame): DataFrame containing genre impacts.

    #Returns:
     #   list: Recommended genres based on user profile.
"""
    recommended_genres = []
    detrimental_genres = []

    # Iterate through each condition in the user profile
    for condition, is_active in user_profile.items():
        if is_active:  # If the condition is active
            # Filter genres that improve this condition
            improve_genres = impact_df[impact_df[condition] == "improve"]["Genre"].tolist()
            # Filter genres that are detrimental for this condition
            detrimental = impact_df[impact_df[condition] == "detrimental"]["Genre"].tolist()

            # Add to the respective lists
            recommended_genres.extend(improve_genres)
            detrimental_genres.extend(detrimental)

    # Remove duplicates and ensure no detrimental genres are recommended
    recommended_genres = list(set(recommended_genres) - set(detrimental_genres))

    return recommended_genres


# Example user profile: The user has insomnia and depression but no anxiety
user_profile_example = {"Insomnia": True, "Anxiety": False, "Depression": True}

# Get recommendations based on the user profile
genre_recommendations = recommend_genres(user_profile_example, genre_impact_df)
"""
